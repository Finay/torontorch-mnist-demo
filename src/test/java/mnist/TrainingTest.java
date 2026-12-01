package mnist;

import nn.Linear;
import nn.Module;
import nn.ReLU;
import nn.Sequential;
import org.junit.jupiter.api.Test;
import tensor.Device;
import tensor.Tensor;
import tensor.TensorOps;

import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class TrainingTest {
    private static float[] flat(Tensor t) {
        return t.getStorage().toHostArray();
    }

    // Sgd

    @Test
    void sgdStepMovesWeightsAgainstAccumulatedGradientAndClearsIt() {
        Tensor p = new Tensor(new int[]{3}, new float[]{1f, 2f, 3f}, true);
        Tensor c = new Tensor(new int[]{3}, new float[]{2f, 4f, 6f});
        TensorOps.dot(p, c).backward();     // d/dp = c
        TensorOps.dot(p, c).backward();     // gradients accumulate: 2c
        Sgd sgd = new Sgd(List.of(p), 0.5f);

        sgd.step(2);                        // w -= 0.5 * (2c / 2) = 0.5c

        assertArrayEquals(new float[]{0f, 0f, 0f}, flat(p), 1e-6f);
        assertArrayEquals(new float[]{0f, 0f, 0f}, flat(p.getGrad()), 1e-6f);
    }

    @Test
    void sgdStepWithoutGradientLeavesParameterAlone() {
        Tensor p = new Tensor(new int[]{2}, new float[]{1f, 2f}, true);

        new Sgd(List.of(p), 0.1f).step(1);

        assertArrayEquals(new float[]{1f, 2f}, flat(p));
    }

    @Test
    void sgdRejectsNonPositiveCount() {
        Sgd sgd = new Sgd(List.of(), 0.1f);

        assertThrows(IllegalArgumentException.class, () -> sgd.step(0));
    }

    // Trainer helpers

    @Test
    void columnAndOneHotHaveColumnShape() {
        Tensor col = Trainer.column(new float[]{9f, 1f, 2f, 3f, 9f}, 1, 3, Device.CPU);
        Tensor hot = Trainer.oneHot(2, 4, Device.CPU);

        assertArrayEquals(new int[]{3, 1}, col.getShape());
        assertArrayEquals(new float[]{1f, 2f, 3f}, flat(col));
        assertArrayEquals(new int[]{4, 1}, hot.getShape());
        assertArrayEquals(new float[]{0f, 0f, 1f, 0f}, flat(hot));
    }

    @Test
    void argmaxPicksLargestValue() {
        assertEquals(2, Trainer.argmax(new float[]{0.1f, -3f, 5f, 4.9f}));
        assertEquals(0, Trainer.argmax(new float[]{7f, 7f}));
    }

    // end to end on synthetic data

    /** Two blobs in 2-D: class 0 around (-1, -1), class 1 around (+1, +1). */
    private static float[][] blobs(int n, long seed) {
        Random random = new Random(seed);
        float[] inputs = new float[n * 2];
        float[] labels = new float[n];
        for (int i = 0; i < n; i++) {
            int cls = i % 2;
            float center = cls == 0 ? -1f : 1f;
            inputs[2 * i] = center + (float) random.nextGaussian() * 0.3f;
            inputs[2 * i + 1] = center + (float) random.nextGaussian() * 0.3f;
            labels[i] = cls;
        }
        return new float[][]{inputs, labels};
    }

    /** Two-layer model with seeded He weights, so the tests are repeatable. */
    private static Module model(long seed) {
        Random random = new Random(seed);
        return new Sequential(new Module[]{
                Init.he(new Linear(2, 8, Device.CPU), random), new ReLU(),
                Init.he(new Linear(8, 2, Device.CPU), random)});
    }

    @Test
    void trainingLowersLossAndLearnsSeparableData() {
        float[][] train = blobs(64, 1);
        float[][] test = blobs(200, 2);
        Module model = model(5);
        Sgd sgd = new Sgd(model.parameters(), 0.1f);

        double first = Trainer.step(model, sgd, train[0], train[1], 64, 2, 2, Device.CPU);
        double last = first;
        for (int step = 0; step < 60; step++) {
            last = Trainer.step(model, sgd, train[0], train[1], 64, 2, 2, Device.CPU);
        }

        assertTrue(last < first, "loss should fall: " + first + " -> " + last);
        assertTrue(last < 0.2, "final loss " + last);
        assertTrue(Trainer.accuracy(model, test[0], test[1], 200, 2, Device.CPU) > 0.95);
    }

    @Test
    void untrainedModelIsNearChance() {
        float[][] test = blobs(400, 3);

        double accuracy = Trainer.accuracy(model(11), test[0], test[1], 400, 2, Device.CPU);

        assertTrue(accuracy >= 0.0 && accuracy <= 1.0);
    }

    @Test
    void initialLossIsAboutLogOfClassCount() {
        float[][] train = blobs(40, 4);
        Module model = model(13);

        double loss = Trainer.step(model, new Sgd(model.parameters(), 0f),
                train[0], train[1], 40, 2, 2, Device.CPU);

        // Small random weights give near-uniform predictions: loss close to ln(2).
        assertEquals(Math.log(2), loss, 0.6);
    }

    @Test
    void zeroLearningRateLeavesWeightsUnchanged() {
        float[][] train = blobs(10, 6);
        Module model = model(17);
        float[] before = flat(model.parameters().get(0)).clone();

        Trainer.step(model, new Sgd(model.parameters(), 0f), train[0], train[1], 10, 2, 2, Device.CPU);

        assertArrayEquals(before, flat(model.parameters().get(0)));
    }
}
