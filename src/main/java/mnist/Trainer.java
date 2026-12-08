package mnist;

import nn.Module;
import tensor.Device;
import tensor.Tensor;
import tensor.TensorOps;

/**
 * Training and evaluation on whole batches.
 * <p>
 * torontorch treats the <em>columns</em> of a matrix as examples: an input of shape [features, n] holds n examples
 * and {@code nn.Linear} turns it into [outputs, n] in a single call. {@code MNISTLoader} returns its images in that
 * layout, so a batch goes straight into the model with no copying or reshaping.
 */
public final class Trainer {
    private Trainer() {
    }

    /**
     * Runs one training step on a batch: forward pass, loss, backward pass and optimiser step.
     *
     * @param inputs  the batch, shape [features, n], one example per column
     * @param labels  the class index of each of the n examples, stored as floats
     * @param classes the number of classes
     * @return the mean cross-entropy loss over the batch
     */
    public static double step(Module model, Sgd opt, Tensor inputs, float[] labels, int classes) {
        Tensor loss = crossEntropy(model.forward(inputs), labels);
        loss.backward();
        opt.step();
        return loss.get(new int[]{0});
    }

    /** Fraction of the examples (columns of {@code inputs}) whose highest-scoring class is the labelled one. */
    public static double accuracy(Module model, Tensor inputs, float[] labels) {
        Tensor logits = model.forward(inputs).contiguous();
        int classes = logits.getShape()[0];
        int n = logits.getShape()[1];
        float[] scores = logits.getStorage().toHostArray();

        int correct = 0;
        for (int b = 0; b < n; b++) {
            int best = 0;
            for (int c = 1; c < classes; c++) {
                if (scores[c * n + b] > scores[best * n + b]) {
                    best = c;
                }
            }
            if (best == (int) labels[b]) {
                correct++;
            }
        }
        return (double) correct / n;
    }

    /**
     * Mean cross-entropy over the columns of a score matrix.
     * <p>
     * {@code nn.Functions.cross_entropy_loss} works on one example: its softmax runs over every element of the
     * tensor, so on a [classes, n] matrix it would normalise across the whole batch. This version normalises each
     * column separately, using only torontorch operations, so autograd handles the backward pass:
     * <pre>
     * logp   = s - log(column sums of exp(s)),   s = logits - column max (a constant, for stability)
     * loss   = -(1 / n) * sum(target * logp)
     * </pre>
     * The column sums are matrix products with a row of ones, and the result is spread back over the rows with a
     * column of ones.
     *
     * @param logits raw scores, shape [classes, n]
     * @param labels the class index of each of the n examples
     * @return the mean loss as a tensor of shape [1]
     */
    public static Tensor crossEntropy(Tensor logits, float[] labels) {
        int classes = logits.getShape()[0];
        int n = logits.getShape()[1];
        Device device = logits.getDevice();
        float[] scores = logits.contiguous().getStorage().toHostArray();

        float[] columnMax = new float[classes * n];
        float[] target = new float[classes * n];
        for (int b = 0; b < n; b++) {
            float max = scores[b];
            for (int c = 1; c < classes; c++) {
                max = Math.max(max, scores[c * n + b]);
            }
            for (int c = 0; c < classes; c++) {
                columnMax[c * n + b] = max;
            }
            target[(int) labels[b] * n + b] = 1f;
        }

        int[] shape = {classes, n};
        Tensor shifted = TensorOps.subtract(logits, new Tensor(shape, columnMax, device));
        Tensor sums = TensorOps.matmul(Tensor.ones(new int[]{1, classes}, device, false), TensorOps.exp(shifted));
        Tensor logSums = TensorOps.matmul(Tensor.ones(new int[]{classes, 1}, device, false), TensorOps.log(sums));
        Tensor logProbs = TensorOps.subtract(shifted, logSums);

        Tensor picked = TensorOps.dot(new Tensor(shape, target, device), logProbs);
        return TensorOps.multiply(picked, new Tensor(new int[]{1}, new float[]{-1f / n}, device));
    }
}
