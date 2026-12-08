package mnist;

/**
 * Receives progress updates while a model trains. All methods do nothing by default, so an implementation only
 * overrides what it needs.
 */
public interface Monitor {
    /** A monitor that ignores everything. */
    Monitor NONE = new Monitor() {
    };

    /**
     * Called after every training step.
     *
     * @param step the number of steps taken so far, starting at 1
     * @param loss the mean loss of that step's batch
     */
    default void onStep(int step, double loss) {
    }

    /**
     * Called at the end of every epoch, after the test accuracy has been measured.
     *
     * @param epoch        the epoch number, starting at 1
     * @param meanLoss     the mean training loss over the epoch
     * @param testAccuracy the accuracy on the test examples, between 0 and 1
     */
    default void onEpoch(int epoch, double meanLoss, double testAccuracy) {
    }

    /** Called once when training has finished. */
    default void onFinished() {
    }
}
