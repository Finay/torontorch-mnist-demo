package mnist;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class CurveTest {
    @Test
    void startsEmpty() {
        Curve curve = new Curve(3);

        assertEquals(0, curve.size());
        assertArrayEquals(new double[0], curve.xs());
        assertArrayEquals(new double[0], curve.ys());
    }

    @Test
    void everyOneKeepsEverySample() {
        Curve curve = new Curve(1);

        assertTrue(curve.add(1, 10));
        assertTrue(curve.add(2, 20));

        assertArrayEquals(new double[]{1, 2}, curve.xs());
        assertArrayEquals(new double[]{10, 20}, curve.ys());
    }

    @Test
    void averagesConsecutiveSamplesAtTheLastX() {
        Curve curve = new Curve(3);

        assertFalse(curve.add(1, 1));
        assertFalse(curve.add(2, 2));
        assertTrue(curve.add(3, 6));         // mean of 1, 2, 6 = 3
        assertFalse(curve.add(4, 10));
        assertFalse(curve.add(5, 20));
        assertTrue(curve.add(6, 30));        // mean of 10, 20, 30 = 20

        assertArrayEquals(new double[]{3, 6}, curve.xs());
        assertArrayEquals(new double[]{3, 20}, curve.ys(), 1e-12);
    }

    @Test
    void anIncompleteGroupProducesNoPoint() {
        Curve curve = new Curve(5);
        curve.add(1, 1);
        curve.add(2, 2);

        assertEquals(0, curve.size());
    }

    @Test
    void growsPastItsInitialCapacity() {
        Curve curve = new Curve(1);
        for (int i = 0; i < 100; i++) {
            curve.add(i, i * 2.0);
        }

        assertEquals(100, curve.size());
        assertEquals(99, curve.xs()[99], 0);
        assertEquals(198, curve.ys()[99], 0);
    }

    @Test
    void returnedArraysAreCopies() {
        Curve curve = new Curve(1);
        curve.add(1, 5);

        curve.xs()[0] = 99;
        curve.ys()[0] = 99;

        assertArrayEquals(new double[]{1}, curve.xs());
        assertArrayEquals(new double[]{5}, curve.ys());
    }

    @Test
    void rejectsAGroupSizeBelowOne() {
        assertThrows(IllegalArgumentException.class, () -> new Curve(0));
    }
}
