package mnist;

import nn.Functions;
import org.junit.jupiter.api.Test;
import tensor.Tensor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Tests of the column-wise cross-entropy used for training on a batch. */
public class LossTest {
    private static float[] flat(Tensor t) {
        return t.getStorage().toHostArray();
    }

    /** Column {@code col} of a row-major [rows, cols] array, as a [rows, 1] tensor. */
    private static Tensor column(float[] data, int rows, int cols, int col) {
        float[] values = new float[rows];
        for (int r = 0; r < rows; r++) {
            values[r] = data[r * cols + col];
        }
        return new Tensor(new int[]{rows, 1}, values);
    }

    private static Tensor oneHot(int cls, int classes) {
        float[] hot = new float[classes];
        hot[cls] = 1f;
        return new Tensor(new int[]{classes, 1}, hot);
    }

    // 3 classes, 4 examples (columns)
    private static final float[] SCORES = {
            1.0f, -2.0f, 0.5f, 3.0f,
            2.0f, 0.0f, 0.5f, -1.0f,
            0.0f, 1.5f, -1.0f, 0.2f};
    private static final float[] LABELS = {1f, 2f, 0f, 0f};

    @Test
    void equalsTheMeanOfTheSingleExampleLossOverColumns() {
        double expected = 0;
        for (int b = 0; b < 4; b++) {
            expected += flat(Functions.cross_entropy_loss(column(SCORES, 3, 4, b), oneHot((int) LABELS[b], 3)))[0];
        }
        expected /= 4;

        Tensor loss = Trainer.crossEntropy(new Tensor(new int[]{3, 4}, SCORES), LABELS);

        assertArrayEquals(new int[]{1}, loss.getShape());
        assertEquals(expected, loss.get(new int[]{0}), 1e-5);
    }

    @Test
    void eachColumnIsNormalisedOnItsOwn() {
        // Row-major [3, 2]: column 0 is (1, 2, 0) and column 1 is (50, -50, 0). A column with extreme values
        // must not change how the other column is scored.
        Tensor batch = Trainer.crossEntropy(
                new Tensor(new int[]{3, 2}, new float[]{1f, 50f, 2f, -50f, 0f, 0f}), new float[]{1f, 0f});
        Tensor first = Trainer.crossEntropy(new Tensor(new int[]{3, 1}, new float[]{1f, 2f, 0f}), new float[]{1f});
        Tensor second = Trainer.crossEntropy(new Tensor(new int[]{3, 1}, new float[]{50f, -50f, 0f}), new float[]{0f});

        assertEquals((flat(first)[0] + flat(second)[0]) / 2, flat(batch)[0], 1e-5);
    }

    @Test
    void gradientIsSoftmaxMinusOneHotOverBatchSize() {
        Tensor logits = new Tensor(new int[]{3, 4}, SCORES, true);

        Trainer.crossEntropy(logits, LABELS).backward();

        float[] grad = flat(logits.getGrad());
        for (int b = 0; b < 4; b++) {
            double sum = 0;
            for (int c = 0; c < 3; c++) {
                sum += Math.exp(SCORES[c * 4 + b]);
            }
            for (int c = 0; c < 3; c++) {
                double p = Math.exp(SCORES[c * 4 + b]) / sum;
                double expected = (p - (c == (int) LABELS[b] ? 1 : 0)) / 4;
                assertEquals(expected, grad[c * 4 + b], 1e-5, "class " + c + ", example " + b);
            }
        }
    }

    @Test
    void uniformScoresGiveLogOfClassCount() {
        Tensor loss = Trainer.crossEntropy(new Tensor(new int[]{4, 2}, new float[8]), new float[]{0f, 3f});

        assertEquals(Math.log(4), loss.get(new int[]{0}), 1e-5);
    }

    @Test
    void hugeScoreGapsStayFinite() {
        // example 0 is confident and right, example 1 is confident and wrong
        Tensor logits = new Tensor(new int[]{2, 2}, new float[]{
                1000f, -300f,
                0f, 300f}, true);

        Tensor loss = Trainer.crossEntropy(logits, new float[]{0f, 0f});
        loss.backward();

        assertEquals((0 + 600) / 2.0, loss.get(new int[]{0}), 1e-3);
        for (float g : flat(logits.getGrad())) {
            assertTrue(Float.isFinite(g));
        }
    }

    @Test
    void lossIsNeverNegative() {
        for (int cls = 0; cls < 3; cls++) {
            Tensor loss = Trainer.crossEntropy(new Tensor(new int[]{3, 1}, new float[]{5f, 1f, -2f}),
                    new float[]{cls});
            assertTrue(loss.get(new int[]{0}) >= 0f);
        }
    }
}
