package mnist;

import nn.Functions;
import nn.Module;
import tensor.Tensor;

import java.util.List;

/** Elementwise max(0, x) as a module, so it can sit inside a Sequential. */
public class ReLU extends Module {
    @Override
    public Tensor forward(Tensor input) {
        return Functions.relu(input);
    }

    @Override
    public List<Tensor> parameters() {
        return List.of();
    }
}
