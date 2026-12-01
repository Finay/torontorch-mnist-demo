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
 * --train-limit N --eval-limit N --data DIR --save FILE --load FILE
 * The flags are described in the README.
 */
public class TrainMNIST {
    private static final String MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/";
    private static final int PIXELS = MNISTLoader.ROWS * MNISTLoader.COLS;
    private static final int CLASSES = 10;

    public static void main(String[] args) throws IOException {
        Config cfg = Config.parse(args);
        Device device = Device.CPU;
        Random random = new Random(cfg.seed);

        System.out.println("Loading MNIST from " + cfg.dataDir + " ...");
        MNISTLoader train = new MNISTLoader(cfg.dataDir, MIRROR, true, device, random);
        MNISTLoader test = new MNISTLoader(cfg.dataDir, MIRROR, false, device, random);
        System.out.printf("train=%d test=%d%n", train.size(), test.size());

        Module model = new Sequential(new Module[]{
                Init.he(new Linear(PIXELS, cfg.hidden, device), random),
                new ReLU(),
                Init.he(new Linear(cfg.hidden, CLASSES, device), random)});

        if (cfg.load != null) {
            model.fromFile(cfg.load);
            System.out.println("Loaded weights from " + cfg.load);
        }

        Sgd optimizer = new Sgd(model.parameters(), cfg.lr);
        int perEpoch = Math.min(cfg.trainLimit, train.size());
        int stepsPerEpoch = Math.max(1, perEpoch / cfg.batch);

        for (int epoch = 1; epoch <= cfg.epochs; epoch++) {
            long start = System.nanoTime();
            double lossSum = 0;
            for (int s = 0; s < stepsPerEpoch; s++) {
                Dataloader.Batch batch = train.getBatch(cfg.batch);
                lossSum += Trainer.step(model, optimizer,
                        batch.getImages().getStorage().toHostArray(),
                        batch.getLabels().getStorage().toHostArray(),
                        cfg.batch, PIXELS, CLASSES, device);
            }
            double seconds = (System.nanoTime() - start) / 1e9;
            System.out.printf("epoch %d/%d  loss %.4f  (%.1fs)%n",
                    epoch, cfg.epochs, lossSum / stepsPerEpoch, seconds);
        }

        int evalCount = Math.min(cfg.evalLimit, test.size());
        Dataloader.Batch eval = test.getBatch(evalCount);
        double accuracy = Trainer.accuracy(model,
                eval.getImages().getStorage().toHostArray(),
                eval.getLabels().getStorage().toHostArray(),
                evalCount, PIXELS, device);
        System.out.printf("test accuracy %.2f%% (%d examples)%n", accuracy * 100, evalCount);

        if (cfg.save != null && cfg.epochs > 0) {
            model.toFile(cfg.save);
            System.out.println("Saved weights to " + cfg.save);
        }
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

        static Config parse(String[] args) {
            Config c = new Config();
            for (int i = 0; i < args.length; i++) {
                if (i + 1 >= args.length) {
                    throw new IllegalArgumentException("Missing value for " + args[i]);
                }
                String value = args[++i];
                switch (args[i - 1]) {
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
                    default -> throw new IllegalArgumentException("Unknown flag " + args[i - 1]);
                }
            }
            if (c.batch <= 0 || c.hidden <= 0 || c.epochs < 0) {
                throw new IllegalArgumentException("batch and hidden must be positive, epochs >= 0");
            }
            return c;
        }
    }
}
