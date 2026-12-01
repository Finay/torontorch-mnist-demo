package mnist;

import nn.Module;
import tensor.Device;
import tensor.Tensor;
import tensor.TensorOps;

import java.util.List;
import java.util.Random;

/**
 * Fully connected layer on column vectors: forward maps an [in, 1] input to
 * weights [out, in] x input + bias [out, 1].
 * <p>
 * Weights use He initialisation (normal with std sqrt(2 / in)) from a seeded Random so
 * runs are reproducible. The bias is stored as [out, 1] so it matches the matmul result.
 */
public class Dense extends Module {
    private final Tensor weights;
    private final Tensor bias;

    public Dense(int in, int out, Device device, Random random) {
        double std = Math.sqrt(2.0 / in);
        float[] w = new float[out * in];
        for (int i = 0; i < w.length; i++) {
            w[i] = (float) (random.nextGaussian() * std);
        }
        this.weights = new Tensor(new int[]{out, in}, w, device, true);
        this.bias = new Tensor(new int[]{out, 1}, new float[out], device, true);
    }

    @Override
    public Tensor forward(Tensor input) {
        return TensorOps.add(TensorOps.matmul(weights, input), bias);
    }

    @Override
    public List<Tensor> parameters() {
        return List.of(weights, bias);
    }
}
