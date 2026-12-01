package mnist;

import tensor.Tensor;
import tensor.TensorOps;

import java.util.List;

/**
 * Plain stochastic gradient descent: w -= lr * grad, then the gradients are cleared.
 * <p>
 * The update is computed with torontorch's own tensor ops. It is copied into the
 * parameter's storage afterwards because the in-place ops refuse tensors that require grad.
 */
public class Sgd {
    private final List<Tensor> params;
    private final float lr;

    public Sgd(List<Tensor> params, float lr) {
        this.params = params;
        this.lr = lr;
    }

    /** Applies one update from the current gradients, then clears them. */
    public void step() {
        for (Tensor p : params) {
            Tensor grad = p.getGrad();
            if (grad == null) {
                continue;
            }
            Tensor scaledGrad = TensorOps.multiply(grad,
                    TensorOps.broadcast(grad.getShape(), new Tensor(lr)));
            Tensor updated = TensorOps.subtract(p, scaledGrad);
            p.getStorage().copyFromHost(updated.getStorage().toHostArray());
            p.zeroGrad();
        }
    }
}
