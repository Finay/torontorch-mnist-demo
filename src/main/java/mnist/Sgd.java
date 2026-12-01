package mnist;

import tensor.Tensor;

import java.util.List;

/**
 * Plain stochastic gradient descent.
 * <p>
 * torontorch accumulates gradients on parameters across backward() calls, so call
 * backward() once per example and then step(n) once: the update is
 * w -= lr * (summed gradient / n), followed by clearing the gradients.
 * Parameters require grad, which torontorch's in-place ops refuse, so the update is
 * written straight to each parameter's storage.
 */
public class Sgd {
    private final List<Tensor> params;
    private final float lr;

    public Sgd(List<Tensor> params, float lr) {
        this.params = params;
        this.lr = lr;
    }

    /** Applies one update using the gradients accumulated from n examples, then clears them. */
    public void step(int n) {
        if (n <= 0) {
            throw new IllegalArgumentException("n must be positive, got " + n);
        }
        float scale = lr / n;
        for (Tensor p : params) {
            Tensor grad = p.getGrad();
            if (grad == null) {
                continue;
            }
            float[] w = p.getStorage().toHostArray();
            float[] g = grad.getStorage().toHostArray();
            for (int i = 0; i < w.length; i++) {
                w[i] -= scale * g[i];
            }
            p.getStorage().copyFromHost(w);
            p.zeroGrad();
        }
    }
}
