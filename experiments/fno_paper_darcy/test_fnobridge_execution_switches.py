import unittest
from dataclasses import replace
from experiments.fno_paper_darcy.frozen_fno_selector import FNOShape
from experiments.fno_paper_darcy.fnobridge_execution_switches import ExecutionSwitches, select_execution_plan

def shape(b=1, ci=128, co=128, h=128, w=128, k=64):
    return FNOShape(batch_size=b, in_channels=ci, out_channels=co, height=h, width=w, modes=k, exact_fp32=True)

class TestSwitches(unittest.TestCase):
    def test_clear_guard_boundaries(self):
        v1 = ExecutionSwitches(full_inverse_clear=True, corner_overlap=True)
        v2 = replace(v1, guard_full_inverse_clear=True)
        for b in (1, 4, 8, 15, 16, 17, 32, 64):
            for h,w,k in ((128,128,64),(256,256,48),(256,256,64),(256,255,64),(256,257,64)):
                s = shape(b=b, h=h, w=w, k=k)
                old = select_execution_plan(s, v1)
                new = select_execution_plan(s, v2)
                expected = dict(old.overrides)
                if b >= 16 and not (b == 16 and h*w <= 16*k*k):
                    expected.pop('highk_scatter_impl', None)
                self.assertEqual(new.overrides, expected)
                self.assertEqual(new.base, old.base)

    def test_large_batch_regression_ablation(self):
        frozen = ExecutionSwitches(full_inverse_clear=True, corner_overlap=True)
        for b in (1, 4, 16, 32, 64):
            for k in (16, 32, 48, 64):
                s = shape(b=b, k=k)
                original = select_execution_plan(s, frozen)
                nolt = select_execution_plan(s, replace(frozen, large_batch_cublaslt=False))
                noclear = select_execution_plan(s, replace(frozen, full_inverse_clear=False))
                expected = dict(original.overrides)
                if expected.get('spectral_mul_impl') == 'cublaslt_strided':
                    del expected['spectral_mul_impl']
                self.assertEqual(nolt.overrides, expected)
                self.assertEqual(noclear.overrides,
                    {k:v for k,v in original.overrides.items() if k != 'highk_scatter_impl'})
                self.assertEqual(nolt.base, original.base)
                self.assertEqual(noclear.base, original.base)

    def test_all_disabled(self):
        off = ExecutionSwitches(False, False, False, False, False)
        for b in (1, 4, 16, 64):
            self.assertEqual(select_execution_plan(shape(b=b), off).overrides, {})
    def test_preserves_original_lowk(self):
        p = select_execution_plan(shape(k=16))
        self.assertEqual(p.overrides, {})
    def test_independent_mm(self):
        on = select_execution_plan(shape())
        off = select_execution_plan(shape(), replace(ExecutionSwitches(), spatial_mm=False))
        self.assertEqual({k:v for k,v in on.overrides.items() if k != 'skip_conv_impl'}, off.overrides)
    def test_l2_requires_reuse(self):
        p = select_execution_plan(shape(), replace(ExecutionSwitches(), spectral_reuse=False))
        self.assertNotIn('spectral_l2_persisting_window_bytes', p.overrides)
    def test_workspace_budget(self):
        self.assertEqual(select_execution_plan(shape()).overrides['spectral_l2_persisting_window_bytes'], 18<<20)
        self.assertEqual(select_execution_plan(shape(w=256)).overrides['spectral_l2_persisting_window_bytes'], 8<<20)
    def test_keeps_truncation(self):
        p = select_execution_plan(shape(h=512, w=512, k=32))
        self.assertEqual(p.overrides, {})
    def test_wide_small_batch(self):
        p = select_execution_plan(shape(b=4, ci=256, co=256))
        self.assertEqual(p.overrides.get('spectral_mul_impl'), 'bsmall')
    def test_projection_combines_with_existing_reuse(self):
        p = select_execution_plan(shape(b=4, ci=256, co=32, h=256, w=256, k=32),
                                  replace(ExecutionSwitches(), specialized_projection=True))
        self.assertTrue(p.base.reuse_enabled)
        self.assertEqual(p.overrides['skip_conv_impl'], 'bmm_out')
        self.assertNotIn('spectral_mul_impl', p.overrides)

    def test_projection_overlap_ablation(self):
        for ci in (96,128,192,256):
            for co in (32,60,64,68,72,96):
                s = shape(b=4, ci=ci, co=co, h=256, w=256, k=32)
                projection = select_execution_plan(s, ExecutionSwitches(specialized_projection=True, overlap=False))
                overlap = select_execution_plan(s, ExecutionSwitches(specialized_projection=True, spatial_mm=False))
                combined = select_execution_plan(s, ExecutionSwitches(specialized_projection=True))
                self.assertEqual(projection.overrides, {'skip_conv_impl':'bmm_out'})
                self.assertEqual(overlap.overrides, {'overlap_skip':True, 'overlap_skip_stage':'after_frontend'})
                self.assertEqual(combined.overrides, dict(projection.overrides, **overlap.overrides))

    def test_bmm_spatial_cpu(self):
        import torch
        from fno_backends.autospectral.native_spectral import NativeHighKSpectralLibrarySkipOp
        torch.set_num_threads(2)
        for batch in (1, 4, 16):
            op = object.__new__(NativeHighKSpectralLibrarySkipOp)
            op.batch_size, op.in_channels, op.out_channels = batch, 17, 9
            op.height, op.width = 8, 12
            op.skip_workspace = torch.empty(batch, 9, 8, 12)
            x = torch.randn(batch, 17, 8, 12)
            w = torch.randn(9, 17, 1, 1)
            bias = torch.randn(9)
            for fused in (True, False):
                y = op._compute_skip_out(x, w, bias, 'bmm_out', fuse_bias_in_epilogue=fused)
                expected = torch.nn.functional.conv2d(x, w, None if fused else bias)
                torch.testing.assert_close(y, expected, rtol=1e-5, atol=1e-5)

    def test_small_frontend_preserves_base(self):
        s = shape(ci=128, co=64, h=144, w=160, k=32)
        old = select_execution_plan(s)
        new = select_execution_plan(s, replace(ExecutionSwitches(), small_full_frontend=True))
        self.assertEqual(new.base, old.base)
        self.assertEqual(new.overrides, {'frontend_layout': 'full_fft'})

    def test_large_frontend_unchanged(self):
        s = shape(ci=128, co=64, h=384, w=384, k=32)
        p = select_execution_plan(s, replace(ExecutionSwitches(), small_full_frontend=True))
        self.assertEqual(p.overrides, {})

    def test_priority_composition(self):
        p = select_execution_plan(shape(ci=256, co=128, w=256),
                                  replace(ExecutionSwitches(), spectral_priority=True))
        self.assertEqual(p.overrides['spectral_mul_impl'], 'gemv_bs1_oc2_cg_u8')
        self.assertEqual(p.overrides['overlap_skip_stage'], 'spectral_first')
        self.assertEqual(p.overrides['skip_conv_impl'], 'cublaslt_out')
        self.assertNotIn('spectral_l2_persisting_window_bytes', p.overrides)

    def test_priority_requires_overlap(self):
        p = select_execution_plan(shape(ci=256),
                                  replace(ExecutionSwitches(), spectral_priority=True, overlap=False))
        self.assertNotIn('overlap_skip_stage', p.overrides)
        self.assertNotIn('skip_cublaslt_sm_count_target', p.overrides)

    def test_priority_resource_hint_is_independent(self):
        s = shape(ci=256, co=128, w=256)
        p16 = select_execution_plan(s, ExecutionSwitches(spectral_priority=True))
        p24 = select_execution_plan(s, ExecutionSwitches(spectral_priority=True, priority_sm_target=24))
        expected = dict(p16.overrides, skip_cublaslt_sm_count_target=24)
        self.assertEqual(p24.overrides, expected)
        self.assertEqual(select_execution_plan(s, ExecutionSwitches(priority_sm_target=24)).overrides,
                         select_execution_plan(s).overrides)
        for invalid in (0, -1, 2.5, True):
            with self.assertRaises(ValueError):
                ExecutionSwitches(priority_sm_target=invalid)

    def test_full_inverse_clear_independent(self):
        for b in (1,4,16):
            s = shape(b=b)
            old = select_execution_plan(s)
            new = select_execution_plan(s, ExecutionSwitches(full_inverse_clear=True))
            self.assertEqual(new.base, old.base)
            expected = (dict(old.overrides, highk_scatter_impl='zero_full')
                        if old.base.composition == 'regular' else old.overrides)
            self.assertEqual(new.overrides, expected)
        s = shape(k=16)
        self.assertEqual(select_execution_plan(s, ExecutionSwitches(full_inverse_clear=True)).overrides, {})

    def test_switch_composition_across_complete_union(self):
        import csv
        from pathlib import Path
        from experiments.fno_paper_darcy.fnobridge_static_guard import select_fnobridge_composition_v3
        manifest = Path(__file__).resolve().parents[2] / 'manifests/forward664.csv'
        with manifest.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 664)
        off = ExecutionSwitches(False, False, False, False, False, False, False, False)
        combined = ExecutionSwitches(specialized_projection=True, small_full_frontend=True, spectral_priority=True)
        for row in rows:
            s = shape(**dict(zip(('b','ci','co','h','w','k'),
                          (int(row[f]) for f in ('batch_size','in_channels','out_channels','height','width','modes')))))
            with self.subTest(shape=s):
                disabled = select_execution_plan(s, off)
                self.assertEqual(disabled.overrides, {})
                self.assertEqual(select_execution_plan(s, combined).base, select_fnobridge_composition_v3(s))
                # Independent switches operate on disjoint base compositions;
                # combining them must preserve every individual override.
                expected = {}
                for switches in (ExecutionSwitches(specialized_projection=True),
                                 ExecutionSwitches(small_full_frontend=True),
                                 ExecutionSwitches(spectral_priority=True)):
                    expected.update(select_execution_plan(s, switches).overrides)
                self.assertEqual(select_execution_plan(s, combined).overrides, expected)

    def test_frozen_complement_complete_union(self):
        import csv
        from pathlib import Path
        manifest = Path(__file__).resolve().parents[2] / 'manifests/forward664.csv'
        with manifest.open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),664)
        for row in rows:
            s=shape(**dict(zip(('b','ci','co','h','w','k'),(int(row[f]) for f in
                ('batch_size','in_channels','out_channels','height','width','modes')))))
            frozen=select_execution_plan(s,ExecutionSwitches(full_inverse_clear=True,corner_overlap=True))
            clear=select_execution_plan(s,ExecutionSwitches(full_inverse_clear=True))
            with self.subTest(shape=s):
                self.assertEqual(frozen.base,clear.base)
                expected=({'overlap_skip':True,'overlap_skip_stage':'after_frontend'}
                          if frozen.base.composition=='corner_reuse' else clear.overrides)
                self.assertEqual(frozen.overrides,expected)
                self.assertNotEqual(frozen.overrides.get('skip_conv_impl'),'bmm_out')
                self.assertNotIn('frontend_layout',frozen.overrides)
                self.assertNotIn('skip_cublaslt_sm_count_target',frozen.overrides)

if __name__ == '__main__': unittest.main()
