package mnist;

import data.Dataloader;
import data.MNISTLoader;
import nn.Linear;
import nn.Module;
import nn.ReLU;
import nn.Sequential;
import tensor.Device;

import java.io.IOException;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Random;

/**
 * Trains a 784 -> hidden -> 10 MLP on MNIST with torontorch.
 * <p>
 * Flags (all optional): --epochs N --lr F --batch N --hidden N --seed N
 * --train-limit N --eval-limit N --data DIR --save FILE --load FILE --gui
 * The flags are described in the README.
 */
public class TrainMNIST {
    private static final String MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/";
    private static final int PIXELS = MNISTLoader.ROWS * MNISTLoader.COLS;
    private static final int CLASSES = 10;

    public static void main(String[] args) throws IOException {
        Config cfg;
        try {
            cfg = Config.parse(args);
        } catch (IllegalArgumentException e) {
            System.err.println("error: " + e.getMessage());
            System.err.println("see the README for the list of flags");
            System.exit(2);
            return;
        }

        Monitor monitor = Monitor.NONE;
        if (cfg.gui) {
            try {
                monitor = GuiMonitor.open();
            } catch (IllegalStateException e) {
                System.err.println("error: " + e.getMessage());
                System.exit(2);
                return;
            }
        }

        Device device = Device.CPU;
        Random random = new Random(cfg.seed);

        System.out.println("Loading MNIST from " + cfg.dataDir + " ...");
        MNISTLoader train = new MNISTLoader(cfg.dataDir, MIRROR, true, device, random);
        MNISTLoader test = new MNISTLoader(cfg.dataDir, MIRROR, false, device, random);
        System.out.printf("train=%d test=%d%n", train.size(), test.size());
        if (cfg.batch > train.size()) {
            throw new IllegalArgumentException("--batch " + cfg.batch + " is larger than the training set");
        }

        Module model = new Sequential(new Module[]{
                new Linear(PIXELS, cfg.hidden, device, random),
                new ReLU(),
                new Linear(cfg.hidden, CLASSES, device, random)});

        if (cfg.load != null) {
            model.fromFile(cfg.load);
            System.out.println("Loaded weights from " + cfg.load);
        }

        Sgd optimizer = new Sgd(model.parameters(), cfg.lr);
        int perEpoch = Math.min(cfg.trainLimit, train.size());
        int stepsPerEpoch = Math.max(1, perEpoch / cfg.batch);
        int evalCount = Math.max(1, Math.min(cfg.evalLimit, test.size()));

        int step = 0;
        double accuracy = Double.NaN;
        for (int epoch = 1; epoch <= cfg.epochs; epoch++) {
            long start = System.nanoTime();
            double lossSum = 0;
            for (int s = 0; s < stepsPerEpoch; s++) {
                Dataloader.Batch batch = train.getBatch(cfg.batch);
                double loss = Trainer.step(model, optimizer, batch.getImages(),
                        batch.getLabels().getStorage().toHostArray(), CLASSES);
                lossSum += loss;
                monitor.onStep(++step, loss);
            }

            accuracy = evaluate(model, test, evalCount);
            double meanLoss = lossSum / stepsPerEpoch;
            double seconds = (System.nanoTime() - start) / 1e9;
            System.out.printf("epoch %d/%d  loss %.4f  test accuracy %.2f%%  (%.1fs)%n",
                    epoch, cfg.epochs, meanLoss, accuracy * 100, seconds);
            monitor.onEpoch(epoch, meanLoss, accuracy);
        }

        if (cfg.epochs == 0) {
            accuracy = evaluate(model, test, evalCount);
        }
        System.out.printf("test accuracy %.2f%% (%d examples)%n", accuracy * 100, evalCount);

        if (cfg.save != null && cfg.epochs > 0) {
            model.toFile(cfg.save);
            System.out.println("Saved weights to " + cfg.save);
        }
        monitor.onFinished();
    }

    /** Accuracy of the model on {@code count} random test examples, evaluated as one batch. */
    private static double evaluate(Module model, MNISTLoader test, int count) {
        Dataloader.Batch batch = test.getBatch(count);
        return Trainer.accuracy(model, batch.getImages(), batch.getLabels().getStorage().toHostArray());
    }

    /** Command line options. */
    static final class Config {
        int epochs = 3;
        float lr = 0.05f;
        int batch = 32;
        int hidden = 128;
        long seed = 42;
        int trainLimit = Integer.MAX_VALUE;
        int evalLimit = Integer.MAX_VALUE;
        Path dataDir = Paths.get("data", "mnist");
        String save = "model.bin";
        String load = null;
        boolean gui = false;

        static Config parse(String[] args) {
            Config c = new Config();
            for (int i = 0; i < args.length; i++) {
                String flag = args[i];
                if (flag.equals("--gui")) {
                    c.gui = true;
                    continue;
                }
                if (i + 1 >= args.length) {
                    throw new IllegalArgumentException("Missing value for " + flag);
                }
                String value = args[++i];
                try {
                    switch (flag) {
                        case "--epochs" -> c.epochs = Integer.parseInt(value);
                        case "--lr" -> c.lr = Float.parseFloat(value);
                        case "--batch" -> c.batch = Integer.parseInt(value);
                        case "--hidden" -> c.hidden = Integer.parseInt(value);
                        case "--seed" -> c.seed = Long.parseLong(value);
                        case "--train-limit" -> c.trainLimit = Integer.parseInt(value);
                        case "--eval-limit" -> c.evalLimit = Integer.parseInt(value);
                        case "--data" -> c.dataDir = Paths.get(value);
                        case "--save" -> c.save = value;
                        case "--load" -> c.load = value;
                        default -> throw new IllegalArgumentException("Unknown flag " + flag);
                    }
                } catch (NumberFormatException e) {
                    throw new IllegalArgumentException("Invalid value for " + flag + ": " + value);
                }
            }
            if (c.batch <= 0 || c.hidden <= 0 || c.epochs < 0) {
                throw new IllegalArgumentException("batch and hidden must be positive, epochs >= 0");
            }
            return c;
        }
    }
}
