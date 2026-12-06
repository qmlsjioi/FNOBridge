"""One training step with the existing PyTorch Darcy model and its optimizer."""
import torch

from experiments.fno_paper_darcy.train_fno2d_darcy_table4 import FNO2d
from fnobridge import FNOBridge, bridge_report


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FNO2d(modes1=4, modes2=4, width=8, padding=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model = FNOBridge(model)

    x = torch.randn(2, 16, 16, 1, device=device)
    target = torch.randn(2, 16, 16, device=device)
    optimizer.zero_grad(set_to_none=True)
    loss = (model(x) - target).square().mean()
    loss.backward()
    optimizer.step()
    print(bridge_report(model))


if __name__ == "__main__":
    main()
