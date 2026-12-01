package mnist;

import nn.Linear;
import org.junit.jupiter.api.Test;
import tensor.Device;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;

public class InitTest {
    private static float[] weights(Linear l) {
        return l.parameters().get(0).getStorage().toHostArray();
    }

    @Test
    void heWeightsHaveStdSqrtTwoOverIn() {
        Linear layer = Init.he(new Linear(400, 100, Device.CPU), new Random(1));

        float[] w = weights(layer);
        double mean = 0;
        for (float v : w) {
            mean += v;
        }
        mean /= w.length;
        double var = 0;
        for (float v : w) {
            var += (v - mean) * (v - mean);
        }
        double std = Math.sqrt(var / w.length);

        assertEquals(0.0, mean, 0.005);
        assertEquals(Math.sqrt(2.0 / 400), std, 0.003);
    }

    @Test
    void biasIsZero() {
        Linear layer = new Linear(10, 5, Device.CPU);
        layer.parameters().get(1).getStorage().copyFromHost(new float[]{1f, 2f, 3f, 4f, 5f});

        Init.he(layer, new Random(1));

        assertArrayEquals(new float[5], layer.parameters().get(1).getStorage().toHostArray());
    }

    @Test
    void sameSeedGivesSameWeightsAndDifferentSeedDoesNot() {
        float[] a = weights(Init.he(new Linear(20, 10, Device.CPU), new Random(5)));
        float[] b = weights(Init.he(new Linear(20, 10, Device.CPU), new Random(5)));
        float[] c = weights(Init.he(new Linear(20, 10, Device.CPU), new Random(6)));

        assertArrayEquals(a, b);
        assertFalse(Arrays.equals(a, c));
    }

    @Test
    void returnsTheSameLayerAndKeepsShapes() {
        Linear layer = new Linear(7, 3, Device.CPU);

        assertSame(layer, Init.he(layer, new Random(1)));
        assertArrayEquals(new int[]{3, 7}, layer.parameters().get(0).getShape());
        assertArrayEquals(new int[]{3, 1}, layer.parameters().get(1).getShape());
    }
}
