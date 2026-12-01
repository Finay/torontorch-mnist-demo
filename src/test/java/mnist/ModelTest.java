package mnist;

import nn.Linear;
import nn.Module;
import nn.ReLU;
import nn.Sequential;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import tensor.Device;
import tensor.Tensor;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class ModelTest {
    @TempDir
    Path tmp;

    private static float[] flat(Tensor t) {
        return t.getStorage().toHostArray();
    }

    private static Tensor column(float... values) {
        return new Tensor(new int[]{values.length, 1}, values);
    }

    @Test
    void linearComputesWeightsTimesInputPlusBias() {
        Linear dense = new Linear(2, 2, Device.CPU);
        Tensor w = dense.parameters().get(0);
        Tensor b = dense.parameters().get(1);
        w.getStorage().copyFromHost(new float[]{1f, 2f, 3f, 4f});
        b.getStorage().copyFromHost(new float[]{10f, 20f});

        Tensor out = dense.forward(column(1f, 1f));

        assertArrayEquals(new int[]{2, 1}, out.getShape());
        assertArrayEquals(new float[]{13f, 27f}, flat(out), 1e-6f);
    }

    @Test
    void linearParametersAreWeightsAndBiasRequiringGrad() {
        Linear dense = new Linear(5, 3, Device.CPU);

        assertEquals(2, dense.parameters().size());
        assertArrayEquals(new int[]{3, 5}, dense.parameters().get(0).getShape());
        assertArrayEquals(new int[]{3, 1}, dense.parameters().get(1).getShape());
        assertTrue(dense.parameters().get(0).requiresGrad());
        assertTrue(dense.parameters().get(1).requiresGrad());
    }

    @Test
    void linearBiasStartsAtZeroAndWeightsAreRandom() {
        Linear a = new Linear(4, 3, Device.CPU);
        Linear b = new Linear(4, 3, Device.CPU);

        assertArrayEquals(new float[3], flat(a.parameters().get(1)));
        assertTrue(!java.util.Arrays.equals(flat(a.parameters().get(0)), flat(b.parameters().get(0))));
    }

    @Test
    void reluZeroesNegativesAndHasNoParameters() {
        ReLU relu = new ReLU();

        Tensor out = relu.forward(column(-2f, 0f, 3f));

        assertArrayEquals(new float[]{0f, 0f, 3f}, flat(out));
        assertTrue(relu.parameters().isEmpty());
    }

    @Test
    void sequentialOfLinearAndReluRunsEndToEnd() {
        Module model = new Sequential(new Module[]{
                new Linear(4, 6, Device.CPU), new ReLU(), new Linear(6, 3, Device.CPU)});

        Tensor out = model.forward(column(1f, 2f, 3f, 4f));

        assertArrayEquals(new int[]{3, 1}, out.getShape());
        assertEquals(4, model.parameters().size());
    }

    @Test
    void saveAndLoadRoundTripsEveryParameter() throws IOException {
        Module saved = new Sequential(new Module[]{
                new Linear(4, 5, Device.CPU), new ReLU(),
                new Linear(5, 2, Device.CPU)});
        Module loaded = new Sequential(new Module[]{
                new Linear(4, 5, Device.CPU), new ReLU(),
                new Linear(5, 2, Device.CPU)});
        Path file = tmp.resolve("model.bin");
        saved.toFile(file.toString());
        assertNotEquals(flat(saved.parameters().get(0))[0], flat(loaded.parameters().get(0))[0]);

        loaded.fromFile(file.toString());

        for (int i = 0; i < saved.parameters().size(); i++) {
            assertArrayEquals(flat(saved.parameters().get(i)), flat(loaded.parameters().get(i)));
        }
        assertEquals(4L * (5 * 4 + 5 + 2 * 5 + 2), Files.size(file));
    }

    @Test
    void loadedModelGivesSameOutputs() throws IOException {
        Module saved = new Sequential(new Module[]{
                new Linear(3, 4, Device.CPU), new ReLU(),
                new Linear(4, 2, Device.CPU)});
        Module loaded = new Sequential(new Module[]{
                new Linear(3, 4, Device.CPU), new ReLU(),
                new Linear(4, 2, Device.CPU)});
        saved.toFile(tmp.resolve("m.bin").toString());
        loaded.fromFile(tmp.resolve("m.bin").toString());

        Tensor x = column(0.5f, -1f, 2f);

        assertArrayEquals(flat(saved.forward(x)), flat(loaded.forward(x)), 1e-6f);
    }
}
