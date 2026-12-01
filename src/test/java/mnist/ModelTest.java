package mnist;

import nn.Module;
import nn.Sequential;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import tensor.Device;
import tensor.Tensor;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;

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
    void denseComputesWeightsTimesInputPlusBias() {
        Dense dense = new Dense(2, 2, Device.CPU, new Random(1));
        Tensor w = dense.parameters().get(0);
        Tensor b = dense.parameters().get(1);
        w.getStorage().copyFromHost(new float[]{1f, 2f, 3f, 4f});
        b.getStorage().copyFromHost(new float[]{10f, 20f});

        Tensor out = dense.forward(column(1f, 1f));

        assertArrayEquals(new int[]{2, 1}, out.getShape());
        assertArrayEquals(new float[]{13f, 27f}, flat(out), 1e-6f);
    }

    @Test
    void denseParametersAreWeightsAndBiasRequiringGrad() {
        Dense dense = new Dense(5, 3, Device.CPU, new Random(1));

        assertEquals(2, dense.parameters().size());
        assertArrayEquals(new int[]{3, 5}, dense.parameters().get(0).getShape());
        assertArrayEquals(new int[]{3, 1}, dense.parameters().get(1).getShape());
        assertTrue(dense.parameters().get(0).requiresGrad());
        assertTrue(dense.parameters().get(1).requiresGrad());
    }

    @Test
    void denseInitialisationIsSeededAndBiasStartsAtZero() {
        Dense a = new Dense(4, 3, Device.CPU, new Random(7));
        Dense b = new Dense(4, 3, Device.CPU, new Random(7));
        Dense c = new Dense(4, 3, Device.CPU, new Random(8));

        assertArrayEquals(flat(a.parameters().get(0)), flat(b.parameters().get(0)));
        assertTrue(!java.util.Arrays.equals(flat(a.parameters().get(0)), flat(c.parameters().get(0))));
        assertArrayEquals(new float[3], flat(a.parameters().get(1)));
    }

    @Test
    void reluZeroesNegativesAndHasNoParameters() {
        ReLU relu = new ReLU();

        Tensor out = relu.forward(column(-2f, 0f, 3f));

        assertArrayEquals(new float[]{0f, 0f, 3f}, flat(out));
        assertTrue(relu.parameters().isEmpty());
    }

    @Test
    void sequentialOfDenseAndReluRunsEndToEnd() {
        Random random = new Random(3);
        Module model = new Sequential(new Module[]{
                new Dense(4, 6, Device.CPU, random), new ReLU(), new Dense(6, 3, Device.CPU, random)});

        Tensor out = model.forward(column(1f, 2f, 3f, 4f));

        assertArrayEquals(new int[]{3, 1}, out.getShape());
        assertEquals(4, model.parameters().size());
    }

    @Test
    void saveAndLoadRoundTripsEveryParameter() throws IOException {
        Module saved = new Sequential(new Module[]{
                new Dense(4, 5, Device.CPU, new Random(1)), new ReLU(),
                new Dense(5, 2, Device.CPU, new Random(2))});
        Module loaded = new Sequential(new Module[]{
                new Dense(4, 5, Device.CPU, new Random(3)), new ReLU(),
                new Dense(5, 2, Device.CPU, new Random(4))});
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
                new Dense(3, 4, Device.CPU, new Random(1)), new ReLU(),
                new Dense(4, 2, Device.CPU, new Random(2))});
        Module loaded = new Sequential(new Module[]{
                new Dense(3, 4, Device.CPU, new Random(9)), new ReLU(),
                new Dense(4, 2, Device.CPU, new Random(9))});
        saved.toFile(tmp.resolve("m.bin").toString());
        loaded.fromFile(tmp.resolve("m.bin").toString());

        Tensor x = column(0.5f, -1f, 2f);

        assertArrayEquals(flat(saved.forward(x)), flat(loaded.forward(x)), 1e-6f);
    }
}
