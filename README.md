# mnist-torontorch

Trains an MNIST digit classifier with [torontorch](https://github.com/Finay/torontorch),
a small Java tensor/autograd library. The model is a 784 → 128 → 10 MLP trained with plain
SGD and cross-entropy loss. It reaches about **96.8% test accuracy after 5 epochs** on the CPU,
at under 3 seconds per epoch. Add `--gui` to watch the loss and accuracy curves live.

## Requirements

- JDK 17+ and Maven
- The [GitHub CLI](https://cli.github.com/), logged in with the `read:packages` scope.
  torontorch is published to GitHub Packages, which needs a token even for public packages:

  ```
  gh auth refresh -h github.com -s read:packages
  ```
- For `--gui`, a graphical display (it does not work on a headless server).

`run.sh` reads your token from `gh auth token` and passes it to Maven through environment
variables (see `settings.xml`). Nothing is written to disk.

## Usage

```
./run.sh train                      # 3 epochs with the defaults
./run.sh train --epochs 5 --lr 0.05
./run.sh train --gui --epochs 5     # with live graphs
./run.sh test                       # unit tests
```

The first run downloads MNIST into `data/mnist/` (cached afterwards). Each epoch prints the mean
training loss and the accuracy on the test examples:

```
epoch 1/5  loss 0.3619  test accuracy 93.44%  (2.9s)
```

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
| `--gui` | off | Show live training graphs and a hardware monitor (takes no value) |

Evaluate a saved model: `./run.sh train --epochs 0 --load model.bin`.

### Live graphs (`--gui`)

`--gui` opens two windows from torontorch's `gui` package:

- **MNIST training:** the training loss (each point is the mean of 20 steps) and the test accuracy
  after each epoch, updated as training runs.
- **Hardware Usage:** CPU, memory and JVM heap.

When training finishes the windows stay open so you can read the final curves, and the program
exits once you close them. Without a display it stops with an error message instead.

## How it works

Almost everything is torontorch:

- **Model:** `Sequential` of `Linear` and `ReLU` modules. `Linear` initialises its weights with a
  seeded He init, so `--seed` makes runs reproducible.
- **Batches:** in torontorch the *columns* of a matrix are examples. `MNISTLoader` returns images
  as `[784, batch]`, and `Linear` maps `[784, batch]` to `[128, batch]`, so a whole minibatch goes
  through the model in one call, with no copying or reshaping.
- **Autograd:** one `backward()` on the batch loss fills in every parameter's gradient.
- **Saving:** `Module.toFile` and `Module.fromFile`.
- **Data:** `MNISTLoader` downloads and serves random batches.
- **Graphs:** `GUI`, `GraphPanel` and `HardwareWindow`.

The app only adds what torontorch does not have:

- `Trainer.crossEntropy`: the loss for a batch. torontorch's `Functions.cross_entropy_loss` handles
  one example, because its softmax runs over every element of the tensor. This version normalises
  each *column* separately, using only `TensorOps` (column sums are matrix products with a row of
  ones), so autograd supplies the gradient. It is numerically stable for large scores.
- `Sgd`: `w -= lr * grad`, computed with `TensorOps` and copied into the parameter's storage,
  because torontorch's in-place ops refuse tensors that require grad. It then clears the gradients.
- `Monitor`, `GuiMonitor`, `Curve`: the progress hooks and the graph updates behind `--gui`.
- `TrainMNIST`: the command line entry point.

## Dependency version

torontorch is read only from GitHub Packages. The version is set by `torontorch.version` in
`pom.xml` (currently `0.2.2`). This demo needs a release **newer than 0.2.1**: it relies on
`Linear` accepting a `[in, batch]` matrix and `MNISTLoader` returning images as `[784, batch]`.
Set the property to the tag you publish.
