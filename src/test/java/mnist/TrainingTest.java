package mnist;

import nn.Functions;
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
import static org.junit.jupiter.api.Assertions.assertTrue;

public class TrainingTest {
    private static float[] flat(Tensor t) {
        return t.getStorage().toHostArray();
    }

    // Sgd

    @Test
    void sgdStepMovesWeightsAgainstGradientAndClearsIt() {
        Tensor p = new Tensor(new int[]{3}, new float[]{1f, 2f, 3f}, true);
        Tensor c = new Tensor(new int[]{3}, new float[]{2f, 4f, 6f});
        TensorOps.dot(p, c).backward();     // d/dp = c
        Sgd sgd = new Sgd(List.of(p), 0.5f);

        sgd.step();                         // w -= 0.5 * c

        assertArrayEquals(new float[]{0f, 0f, 0f}, flat(p), 1e-6f);
        assertArrayEquals(new float[]{0f, 0f, 0f}, flat(p.getGrad()), 1e-6f);
    }

    @Test
    void sgdUsesGradientsAccumulatedAcrossBackwardCalls() {
        Tensor p = new Tensor(new int[]{2}, new float[]{10f, 10f}, true);
        Tensor c = new Tensor(new int[]{2}, new float[]{1f, 2f});
        TensorOps.dot(p, c).backward();
        TensorOps.dot(p, c).backward();     // accumulated gradient: 2c

        new Sgd(List.of(p), 1f).step();

        assertArrayEquals(new float[]{8f, 6f}, flat(p), 1e-6f);
    }

    @Test
    void sgdStepWithoutGradientLeavesParameterAlone() {
        Tensor p = new Tensor(new int[]{2}, new float[]{1f, 2f}, true);

        new Sgd(List.of(p), 0.1f).step();

        assertArrayEquals(new float[]{1f, 2f}, flat(p));
    }

    @Test
    void sgdStepUpdatesTheParameterTensorItself() {
        Tensor p = new Tensor(new int[]{2}, new float[]{1f, 1f}, true);
        Tensor c = new Tensor(new int[]{2}, new float[]{1f, 1f});
        TensorOps.dot(p, c).backward();
        Sgd sgd = new Sgd(List.of(p), 0.25f);

        sgd.step();
        sgd.step();                         // gradient was cleared, so no second move

        assertArrayEquals(new float[]{0.75f, 0.75f}, flat(p), 1e-6f);
    }

    // synthetic data: examples are the columns of a [2, n] matrix

    /** Two blobs in 2-D: class 0 around (-1, -1), class 1 around (+1, +1). */
    private static final class Blobs {
        final Tensor inputs;
        final float[] labels;

        Blobs(int n, long seed) {
            Random random = new Random(seed);
            float[] data = new float[2 * n];
            labels = new float[n];
            for (int i = 0; i < n; i++) {
                int cls = i % 2;
                float center = cls == 0 ? -1f : 1f;
                data[i] = center + (float) random.nextGaussian() * 0.3f;          // row 0
                data[n + i] = center + (float) random.nextGaussian() * 0.3f;      // row 1
                labels[i] = cls;
            }
            inputs = new Tensor(new int[]{2, n}, data);
        }
    }

    /** Two-layer model with seeded weights, so the tests are repeatable. */
    private static Module model(long seed) {
        Random random = new Random(seed);
        return new Sequential(new Module[]{
                new Linear(2, 8, Device.CPU, random), new ReLU(),
                new Linear(8, 2, Device.CPU, random)});
    }

    // Trainer

    @Test
    void trainingLowersLossAndLearnsSeparableData() {
        Blobs train = new Blobs(64, 1);
        Blobs test = new Blobs(200, 2);
        Module model = model(5);
        Sgd sgd = new Sgd(model.parameters(), 0.1f);

        double first = Trainer.step(model, sgd, train.inputs, train.labels, 2);
        double last = first;
        for (int step = 0; step < 60; step++) {
            last = Trainer.step(model, sgd, train.inputs, train.labels, 2);
        }

        assertTrue(last < first, "loss should fall: " + first + " -> " + last);
        assertTrue(last < 0.2, "final loss " + last);
        assertTrue(Trainer.accuracy(model, test.inputs, test.labels) > 0.95);
    }

    @Test
    void initialLossIsAboutLogOfClassCount() {
        Blobs train = new Blobs(40, 4);
        Module model = model(13);

        double loss = Trainer.step(model, new Sgd(model.parameters(), 0f), train.inputs, train.labels, 2);

        // Small random weights give near-uniform predictions: loss close to ln(2).
        assertEquals(Math.log(2), loss, 0.6);
    }

    @Test
    void batchStepEqualsAveragedPerExampleGradients() {
        Blobs data = new Blobs(4, 8);
        Module batched = model(21);
        Module manual = model(21);

        Trainer.step(batched, new Sgd(batched.parameters(), 0.3f), data.inputs, data.labels, 2);

        float[] all = flat(data.inputs);
        for (int i = 0; i < 4; i++) {
            Tensor x = new Tensor(new int[]{2, 1}, new float[]{all[i], all[4 + i]});
            float[] hot = new float[2];
            hot[(int) data.labels[i]] = 1f;
            Functions.cross_entropy_loss(manual.forward(x), new Tensor(new int[]{2, 1}, hot)).backward();
        }
        new Sgd(manual.parameters(), 0.3f / 4).step();   // lr / n applied to the summed gradient

        for (int i = 0; i < batched.parameters().size(); i++) {
            assertArrayEquals(flat(manual.parameters().get(i)), flat(batched.parameters().get(i)), 1e-5f);
        }
    }

    @Test
    void zeroLearningRateLeavesWeightsUnchanged() {
        Blobs train = new Blobs(10, 6);
        Module model = model(17);
        float[] before = flat(model.parameters().get(0)).clone();

        Trainer.step(model, new Sgd(model.parameters(), 0f), train.inputs, train.labels, 2);

        assertArrayEquals(before, flat(model.parameters().get(0)));
    }

    // accuracy

    /** A Linear(2, 2) that outputs its input unchanged, so the larger input row is the predicted class. */
    private static Linear identity() {
        Linear layer = new Linear(2, 2, Device.CPU);
        layer.parameters().get(0).getStorage().copyFromHost(new float[]{1f, 0f, 0f, 1f});
        return layer;
    }

    @Test
    void accuracyCountsColumnsWhoseLargestScoreIsTheLabel() {
        // columns: (3, 1) -> class 0, (0, 2) -> class 1, (5, 4) -> class 0, (1, 6) -> class 1
        Tensor inputs = new Tensor(new int[]{2, 4}, new float[]{
                3f, 0f, 5f, 1f,
                1f, 2f, 4f, 6f});

        assertEquals(1.0, Trainer.accuracy(identity(), inputs, new float[]{0f, 1f, 0f, 1f}), 1e-9);
        assertEquals(0.5, Trainer.accuracy(identity(), inputs, new float[]{0f, 1f, 1f, 0f}), 1e-9);
        assertEquals(0.0, Trainer.accuracy(identity(), inputs, new float[]{1f, 0f, 1f, 0f}), 1e-9);
    }

    @Test
    void accuracyOfAnUntrainedModelIsAProbability() {
        Blobs test = new Blobs(400, 3);

        double accuracy = Trainer.accuracy(model(11), test.inputs, test.labels);

        assertTrue(accuracy >= 0.0 && accuracy <= 1.0);
    }
}
