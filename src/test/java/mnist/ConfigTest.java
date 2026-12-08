package mnist;

import org.junit.jupiter.api.Test;

import java.awt.GraphicsEnvironment;
import java.nio.file.Paths;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** Tests of the command line flags and of the GUI monitor's guard. */
public class ConfigTest {
    private static TrainMNIST.Config parse(String... args) {
        return TrainMNIST.Config.parse(args);
    }

    @Test
    void defaultsAreSensible() {
        TrainMNIST.Config c = parse();

        assertEquals(3, c.epochs);
        assertEquals(0.05f, c.lr, 1e-9f);
        assertEquals(32, c.batch);
        assertEquals(128, c.hidden);
        assertEquals(42L, c.seed);
        assertEquals("model.bin", c.save);
        assertNull(c.load);
        assertEquals(Paths.get("data", "mnist"), c.dataDir);
        assertFalse(c.gui);
    }

    @Test
    void guiIsOffUnlessRequested() {
        assertFalse(parse("--epochs", "2").gui);
    }

    @Test
    void guiFlagTakesNoValue() {
        assertTrue(parse("--gui").gui);
    }

    @Test
    void guiFlagWorksInAnyPositionWithoutSwallowingTheNextFlag() {
        TrainMNIST.Config first = parse("--gui", "--epochs", "5");
        TrainMNIST.Config middle = parse("--lr", "0.1", "--gui", "--batch", "64");
        TrainMNIST.Config last = parse("--epochs", "7", "--gui");

        assertTrue(first.gui);
        assertEquals(5, first.epochs);
        assertTrue(middle.gui);
        assertEquals(0.1f, middle.lr, 1e-9f);
        assertEquals(64, middle.batch);
        assertTrue(last.gui);
        assertEquals(7, last.epochs);
    }

    @Test
    void valueFlagsAreParsed() {
        TrainMNIST.Config c = parse("--epochs", "5", "--lr", "0.2", "--batch", "16", "--hidden", "64",
                "--seed", "7", "--train-limit", "1000", "--eval-limit", "500", "--data", "d",
                "--save", "out.bin", "--load", "in.bin");

        assertEquals(5, c.epochs);
        assertEquals(0.2f, c.lr, 1e-9f);
        assertEquals(16, c.batch);
        assertEquals(64, c.hidden);
        assertEquals(7L, c.seed);
        assertEquals(1000, c.trainLimit);
        assertEquals(500, c.evalLimit);
        assertEquals(Paths.get("d"), c.dataDir);
        assertEquals("out.bin", c.save);
        assertEquals("in.bin", c.load);
    }

    @Test
    void rejectsUnknownFlags() {
        assertThrows(IllegalArgumentException.class, () -> parse("--verbose", "yes"));
    }

    @Test
    void rejectsAFlagWithoutItsValue() {
        assertThrows(IllegalArgumentException.class, () -> parse("--epochs"));
    }

    @Test
    void explainsANonNumericValue() {
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class, () -> parse("--epochs", "many"));

        assertTrue(e.getMessage().contains("--epochs"));
        assertTrue(e.getMessage().contains("many"));
    }

    @Test
    void rejectsInvalidSizes() {
        assertThrows(IllegalArgumentException.class, () -> parse("--batch", "0"));
        assertThrows(IllegalArgumentException.class, () -> parse("--hidden", "-1"));
        assertThrows(IllegalArgumentException.class, () -> parse("--epochs", "-1"));
    }

    @Test
    void zeroEpochsIsAllowedForEvaluationOnly() {
        assertEquals(0, parse("--epochs", "0", "--load", "m.bin").epochs);
    }

    @Test
    void guiMonitorRefusesToOpenWithoutADisplay() {
        // The test run is headless (see pom.xml), so this never opens a window.
        assumeTrue(GraphicsEnvironment.isHeadless());

        assertThrows(IllegalStateException.class, GuiMonitor::open);
    }

    @Test
    void noMonitorIgnoresEverything() {
        Monitor.NONE.onStep(1, 0.5);
        Monitor.NONE.onEpoch(1, 0.5, 0.9);
        Monitor.NONE.onFinished();
    }
}
