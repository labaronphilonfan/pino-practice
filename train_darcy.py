"""
Minimal FNO training run on the bundled small Darcy-flow benchmark.
Darcy: input function = diffusion coefficient a(x) -> output function = solution u(x).
"""
import torch
from neuralop.models import FNO
from neuralop.data.datasets import load_darcy_flow_small


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    train_loader, test_loaders, data_processor = load_darcy_flow_small(
        n_train=1000, batch_size=32,
        test_resolutions=[16, 32], n_tests=[100, 50],
        test_batch_sizes=[32, 32],
    )
    data_processor = data_processor.to(device)

    model = FNO(n_modes=(12, 12), hidden_channels=32,
                in_channels=1, out_channels=1).to(device)
    print("params:", sum(p.numel() for p in model.parameters()))

    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossfn = torch.nn.MSELoss()

    for epoch in range(20):
        model.train()
        total = 0.0
        for batch in train_loader:
            batch = data_processor.preprocess(batch)
            opt.zero_grad()
            out = model(batch["x"])
            out, batch = data_processor.postprocess(out, batch)
            loss = lossfn(out, batch["y"])
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"epoch {epoch:2d}  train_mse {total/len(train_loader):.5f}")

    print("done.")


if __name__ == "__main__":
    main()
