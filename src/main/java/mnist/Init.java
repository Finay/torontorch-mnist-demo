package mnist;

import nn.Linear;
import tensor.Tensor;

import java.util.List;
import java.util.Random;

/**
 * Weight initialisation for torontorch layers.
 * <p>
 * nn.Linear draws weights from a standard normal. With 784 inputs that gives logits with
 * a standard deviation near 100, which underflows softmax probabilities to 0 and turns the
 * cross-entropy into NaN. He initialisation (std sqrt(2 / in)) keeps activations
 * at a sensible scale, and a seeded Random makes runs reproducible.
 */
public final class Init {
    private Init() {
    }

    /** Overwrites the layer's weights with N(0, 2 / in) values and its bias with zeros. */
    public static Linear he(Linear layer, Random random) {
        List<Tensor> params = layer.parameters();
        Tensor weights = params.get(0);
        Tensor bias = params.get(1);

        int in = weights.getShape()[1];
        double std = Math.sqrt(2.0 / in);
        float[] w = new float[weights.getStorage().size()];
        for (int i = 0; i < w.length; i++) {
            w[i] = (float) (random.nextGaussian() * std);
        }
        weights.getStorage().copyFromHost(w);
        bias.getStorage().copyFromHost(new float[bias.getStorage().size()]);
        return layer;
    }
}
