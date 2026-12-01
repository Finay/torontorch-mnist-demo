package mnist;

import nn.Functions;
import nn.Module;
import tensor.Device;
import tensor.Tensor;

import java.util.Arrays;

/**
 * Training and evaluation over flat example arrays. Examples are processed one at a
 * time: torontorch's matmul works on [features, 1] columns and its cross-entropy on a
 * single sample, so a minibatch is a loop of forward/backward calls that share one update.
 */
public final class Trainer {
    private Trainer() {
    }

    /**
     * Runs forward and backward on n examples, then applies one optimiser step.
     *
     * @param inputs  n * inDim values, example after example
     * @param labels  n class indices, stored as floats
     * @return mean cross-entropy loss over the n examples
     */
    public static double step(Module model, Sgd opt, float[] inputs, float[] labels,
                              int n, int inDim, int classes, Device device) {
        double total = 0;
        for (int i = 0; i < n; i++) {
            Tensor x = column(inputs, i * inDim, inDim, device);
            Tensor target = oneHot((int) labels[i], classes, device);

            Tensor loss = Functions.cross_entropy_loss(model.forward(x), target);
            loss.backward();
            total += loss.get(new int[]{0});
        }
        opt.step(n);
        return total / n;
    }

    /** Fraction of the n examples whose highest-scoring class is the labelled one. */
    public static double accuracy(Module model, float[] inputs, float[] labels,
                                  int n, int inDim, Device device) {
        int correct = 0;
        for (int i = 0; i < n; i++) {
            Tensor x = column(inputs, i * inDim, inDim, device);
            float[] logits = model.forward(x).getStorage().toHostArray();
            if (argmax(logits) == (int) labels[i]) {
                correct++;
            }
        }
        return (double) correct / n;
    }

    static int argmax(float[] values) {
        int best = 0;
        for (int i = 1; i < values.length; i++) {
            if (values[i] > values[best]) {
                best = i;
            }
        }
        return best;
    }

    /** Copies length values starting at offset into an [length, 1] tensor. */
    static Tensor column(float[] data, int offset, int length, Device device) {
        return new Tensor(new int[]{length, 1},
                Arrays.copyOfRange(data, offset, offset + length), device);
    }

    /** A [classes, 1] tensor with a 1 at the given class. */
    static Tensor oneHot(int cls, int classes, Device device) {
        float[] data = new float[classes];
        data[cls] = 1f;
        return new Tensor(new int[]{classes, 1}, data, device);
    }
}
