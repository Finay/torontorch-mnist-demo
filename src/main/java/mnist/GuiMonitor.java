package mnist;

import gui.DisplayWindow;
import gui.GUI;
import gui.GraphPanel;
import gui.HardwareWindow;

import java.awt.GraphicsEnvironment;

/**
 * Shows training progress in torontorch's Swing windows while the model trains.
 * <p>
 * One window holds two live graphs: the training loss, averaged over {@value #STEPS_PER_POINT} steps per point,
 * and the test accuracy after each epoch. A second window shows CPU, memory and heap usage. Both windows
 * can be updated from the training thread. When training ends they stay open so the final curves can be read,
 * and the program exits once they are closed.
 */
public final class GuiMonitor implements Monitor {
    /** How many training steps are averaged into one point of the loss graph. */
    static final int STEPS_PER_POINT = 20;

    private final GraphPanel lossGraph = new GraphPanel("Training loss", "step", "loss");
    private final GraphPanel accuracyGraph = new GraphPanel("Test accuracy", "epoch", "accuracy (%)");
    private final Curve lossCurve = new Curve(STEPS_PER_POINT);
    private final Curve accuracyCurve = new Curve(1);

    private GraphPanel.Line lossLine;
    private GraphPanel.Line accuracyLine;

    private GuiMonitor() {
    }

    /**
     * Opens the windows.
     *
     * @throws IllegalStateException if there is no display to draw on
     */
    public static GuiMonitor open() {
        if (GraphicsEnvironment.isHeadless()) {
            throw new IllegalStateException("--gui needs a graphical display, but this environment is headless");
        }

        GuiMonitor monitor = new GuiMonitor();

        DisplayWindow window = GUI.createWindow("MNIST training");
        window.addComponent(monitor.lossGraph);
        window.addComponent(monitor.accuracyGraph);
        window.show();

        HardwareWindow hardware = GUI.createHardwareWindow();
        hardware.show();

        return monitor;
    }

    @Override
    public void onStep(int step, double loss) {
        if (lossCurve.add(step, loss)) {
            lossLine = draw(lossGraph, lossLine, "train loss", lossCurve);
        }
    }

    @Override
    public void onEpoch(int epoch, double meanLoss, double testAccuracy) {
        accuracyCurve.add(epoch, testAccuracy * 100);
        accuracyLine = draw(accuracyGraph, accuracyLine, "test accuracy", accuracyCurve);
    }

    @Override
    public void onFinished() {
        System.out.println("Training finished. Close the windows to exit.");
    }

    /** Creates the graph's line on the first call and updates it afterwards. */
    private static GraphPanel.Line draw(GraphPanel graph, GraphPanel.Line line, String name, Curve curve) {
        if (line == null) {
            return graph.addLine(name, curve.xs(), curve.ys());
        }
        line.update(curve.xs(), curve.ys());
        return line;
    }
}
