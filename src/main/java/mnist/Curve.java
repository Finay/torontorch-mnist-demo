package mnist;

import java.util.Arrays;

/**
 * A growing list of (x, y) points for a graph, with optional averaging.
 * <p>
 * With {@code every = k}, each point is the mean of k consecutive samples, placed at the x of the last one. A noisy
 * per-step loss then becomes a readable curve with a bounded number of points.
 */
final class Curve {
    private final int every;
    private double sum;
    private int count;
    private double[] xs = new double[16];
    private double[] ys = new double[16];
    private int size;

    /** @param every how many samples to average into each point; 1 keeps every sample */
    Curve(int every) {
        if (every < 1) {
            throw new IllegalArgumentException("every must be at least 1, got " + every);
        }
        this.every = every;
    }

    /**
     * Adds a sample.
     *
     * @return {@code true} if it completed a point, so the graph should be redrawn
     */
    boolean add(double x, double y) {
        sum += y;
        count++;
        if (count < every) {
            return false;
        }
        if (size == xs.length) {
            xs = Arrays.copyOf(xs, size * 2);
            ys = Arrays.copyOf(ys, size * 2);
        }
        xs[size] = x;
        ys[size] = sum / count;
        size++;
        sum = 0;
        count = 0;
        return true;
    }

    /** Number of completed points. */
    int size() {
        return size;
    }

    /** A copy of the x values of the completed points. */
    double[] xs() {
        return Arrays.copyOf(xs, size);
    }

    /** A copy of the y values of the completed points. */
    double[] ys() {
        return Arrays.copyOf(ys, size);
    }
}
