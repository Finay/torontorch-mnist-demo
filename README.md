# mnist-torontorch

Trains an MNIST digit classifier with [torontorch](https://github.com/Finay/torontorch),
a small Java tensor/autograd library. The model is a 784 → 128 → 10 MLP trained with plain
SGD and cross-entropy loss. It reaches about **96.7% test accuracy after 5 epochs** on the CPU
(roughly 15–20 s per epoch).

## Requirements

- JDK 17+ and Maven
- The [GitHub CLI](https://cli.github.com/), logged in with the `read:packages` scope.
  torontorch is published to GitHub Packages, which needs a token even for public packages:

  ```
  gh auth refresh -h github.com -s read:packages
  ```

`run.sh` reads your token from `gh auth token` and passes it to Maven through environment
variables (see `settings.xml`). Nothing is written to disk.

## Usage

```
./run.sh train                      # 3 epochs with the defaults
./run.sh train --epochs 5 --lr 0.05
./run.sh test                       # unit tests
```

The first run downloads MNIST into `data/mnist/` (cached afterwards).

| Flag | Default | Meaning |
|---|---|---|
| `--epochs N` | 3 | Passes over the training set (use 0 with `--load` to only evaluate) |
| `--lr F` | 0.05 | SGD learning rate |
| `--batch N` | 32 | Examples per weight update |
| `--hidden N` | 128 | Hidden layer width |
| `--seed N` | 42 | Seeds weight init and batch sampling |
| `--train-limit N` | all | Examples per epoch, for quick runs |
| `--eval-limit N` | all | Test examples to evaluate on |
| `--data DIR` | `data/mnist` | Where MNIST is cached |
| `--save FILE` | `model.bin` | Where to write the trained weights |
| `--load FILE` | none | Load weights before training or evaluating |

Evaluate a saved model: `./run.sh train --epochs 0 --load model.bin`.

## How it works

- torontorch's `Linear` and `ReLU` modules, combined with `Sequential`.
- `Init`: `Linear` draws weights from a standard normal, which at 784 inputs gives logits near
  100 and a NaN cross-entropy (softmax probabilities underflow to 0, and `0 * log(0)` is NaN).
  `Init.he` re-initialises each layer with seeded He weights (std `sqrt(2 / in)`), which also
  makes `--seed` reproducible.
- `Sgd`: gradient descent. torontorch accumulates gradients across `backward()` calls, so a
  minibatch is one `backward()` per example followed by a single `step(n)`. Parameters require
  grad, which torontorch's in-place ops refuse, so the update is written to their storage.
- `Trainer`: the per-example forward/backward loop and accuracy evaluation. torontorch's
  matmul works on `[features, 1]` columns and its cross-entropy on one sample at a time, so
  examples are processed individually rather than as a batched tensor.
- `TrainMNIST`: command line entry point using torontorch's `MNISTLoader`.

## Dependency version

The torontorch version is set by `torontorch.version` in `pom.xml`. It is `0.3.0`: the first
release that has the `[out, 1]` bias `Linear` and `nn.ReLU` (0.2.0 has neither). Update the
property to match the tag you publish.
