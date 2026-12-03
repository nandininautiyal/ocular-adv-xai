"""
scripts/25_adversarial_finetune.py

Adversarial fine-tuning of a trained recognition model: the defence model.

Starts from a checkpoint trained by 03 (attn, attn_mask, gap or baseline) and fine-tunes it on
adversarial images made on the fly by FGSM with a random start ("fast adversarial training",
Wong, Rice & Kolter, ICLR 2020): for every training batch

    delta0 ~ U(-eps, eps)
    x'     = clip(x + delta0)
    x_adv  = clip(x + clip(x' - x + alpha * sign(grad_x' L_margin(x')), -eps, eps))      alpha = 1.25 eps

where L_margin is the margin loss of the margin-free ArcFace logits (best other logit minus the
true logit), the loss every attack of this repository uses (src/attacks/whitebox.py): the
cross-entropy of a scale-64 ArcFace saturates and its input gradient vanishes. The model is then
trained on x_adv with the same objective 03 trains it with: the cross-entropy of the ArcFace
output with the margin (labels as input) and, for attn_mask, + lambda x KL(eye-region target ||
attention map of x_adv). For attn_mask the mask loss is computed on the ADVERSARIAL image, so
the anatomical supervision asks the attention to stay on the eye under attack.
--clean-weight w > 0 trains on (1 - w) x adversarial + w x clean loss instead.

--attack-steps K > 1 makes the training attack PGD with K steps (random start, step 2.5 eps / K, Madry et al.
2018) instead of the single FGSM step: about (K + 1) / 2 times the cost of FGSM training, more reliable.

--train-all-layers makes every layer trainable. The checkpoints of 03 train only the layers from
fine_tune_at (100 of Xception's 132) on, as the base paper does; the first run of notebook 5 (2 Dec 2026) kept
that, and neither model became robust (PGD accuracy 0 in all 8 epochs, FGSM accuracy 1-6 %): with the entry and
middle flow frozen, the features where a small pixel perturbation takes hold cannot change.

--keep-bn-frozen (with --train-all-layers) leaves every BatchNormalization layer untrainable, so it keeps using its
stored statistics (Keras runs an untrainable BatchNormalization layer in inference mode) while the convolutions
learn. The second run of notebook 5 (3 Dec 2026) trained every layer including batch norm at learning rate 1e-4:
clean validation accuracy fell to chance (0.2 %) in the first epoch for both recipes, the known collapse of
fine-tuning a Keras model with its batch-norm layers switched to batch statistics.

--abort-clean-below a: if clean validation accuracy after epoch 1 is below a, training stops there (the run is
recorded as finished with aborted = true), so a collapse costs one epoch instead of a session.

Fast adversarial training can overfit catastrophically: the model becomes robust to the
single FGSM step it trains on but not to PGD. After every epoch a fixed validation subset
(--val-images, the first images of the validation split in file order) is attacked with FGSM and
with PGD (--val-pgd-steps steps, random start, margin loss, as whitebox.pgd) at the training
budget, and the best checkpoint is the epoch with the highest PGD accuracy (ties: highest FGSM accuracy,
then highest clean accuracy), so a collapse is never the saved model. The log keeps val_clean_acc (margin-free), val_fgsm_acc, val_pgd_acc and
co_gap = val_fgsm_acc - val_pgd_acc (a gap above 0.2 is reported as a likely collapse).

The checkpoint is the plain inference model (dual input [image, label]; same layers and name
as the starting model, so model_arch() still tells attn from attn_mask), loadable by
load_checkpoint and usable by 04, 15, 22, 24 like any other checkpoint.

Resume (--resume): BackupAndRestore keeps model, optimizer and epoch after every epoch in
<out-dir>/backup_<tag>; the best PGD accuracy so far and its epoch are kept in
backup_<tag>/state.json. Run the same command again after copying back the out-dir.

Writes to --out-dir:
  Xception_ArcFace_<tag>.keras   best epoch by val_pgd_acc
  class_index_<tag>.json         copy of the starting model's class index (the classes do not change)
  log_<tag>.csv                  one row per epoch
  run_<tag>.json                 settings, epochs, best epoch, timings, finished flag
  results_<tag>.json             test accuracy (margin-free) of the best checkpoint, clean

Usage:
  python scripts/25_adversarial_finetune.py --init-ckpt .../Xception_ArcFace_an_attn_s1.keras \
      --class-index .../class_index_an_attn_s1.json --split-dir /tmp/ocular_cross_session --n-classes 300 \
      --cfg configs/anatomy.yml --eps-levels 2 --epochs 8 --resume --out-dir /kaggle/working/trained_models \
      --tag an_attn_at_s1
  attn_mask: add --masks masks64_an.npz (the mask loss weight is the cfg's lambda unless --mask-loss-weight)
"""
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import argparse
import importlib.util
import json
import shutil
import sys
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.callbacks import BackupAndRestore, Callback, CSVLogger, LearningRateScheduler
from tensorflow.keras.preprocessing.image import ImageDataGenerator

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
from src.attacks.whitebox import fgsm, pgd  # noqa: E402
from src.data.masked_generator import MODES, MaskTable  # noqa: E402
from src.models.anatomy_model import MASK_LOSS_ARCHS, anatomy_settings, mask_kl, model_arch  # noqa: E402
from src.models.arcface_inference import find_arcface_layer, load_checkpoint, predict_labels  # noqa: E402
from src.models.recognition_model import load_cfg  # noqa: E402


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"script_{name}", os.path.join(REPO, "scripts", f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T03 = _load_script("03_train_baseline")   # generators, class list, hashing, git state, JSON helpers


def save_inference_model(net, path):
    """Save *net* atomically (<name>.partial.keras, then renamed) so that load_checkpoint can read it back.

    The vendored ArcFace.build passes only the embedding shape to Layer.build, so a model that was loaded from
    a file (not built by calling its layers) records a one-shape build config that ArcFace.build cannot read
    on the next load. The config is put back to the [embedding shape, label shape] that 03's checkpoints hold.
    """
    arc = find_arcface_layer(net)
    arc._build_input_shape = [tf.TensorShape(t.shape) for t in arc.input]
    root, ext = os.path.splitext(path)
    net.save(f"{root}.partial{ext}")
    os.replace(f"{root}.partial{ext}", path)


def margin_loss(logits, y):
    """Sum over the batch of (best other logit - true logit); y one-hot."""
    true = tf.reduce_sum(y * logits, axis=1)
    other = tf.reduce_max(logits - 1e9 * y, axis=1)
    return tf.reduce_sum(other - true)


class AdvTrainer(tf.keras.Model):
    """Trains *net* (the inference model) on FGSM-random-start images; saves and restores *net*."""

    def __init__(self, net, eps, alpha, clean_weight=0.0, mask_loss_weight=None, steps=1, **kwargs):
        super().__init__(name=f"{net.name}_adv_trainer", **kwargs)
        self.net = net
        self.arcface = find_arcface_layer(net)
        self.embed = tf.keras.Model(net.inputs[0], self.arcface.input[0], name=f"{net.name}_embed")
        self.eps, self.alpha, self.clean_weight = float(eps), float(alpha), float(clean_weight)
        self.steps = int(steps)
        self.with_mask = mask_loss_weight is not None
        self.mask_loss_weight = float(mask_loss_weight or 0.0)
        if self.with_mask:
            maps = net.get_layer("attention_pool").output[1]
            self.maps_model = tf.keras.Model(net.inputs[:2], [net.output, maps], name=f"{net.name}_with_maps")
        self.ce_fn = tf.keras.losses.CategoricalCrossentropy()
        self.trackers = {k: tf.keras.metrics.Mean(name=k) for k in ("loss", "ce_adv", "ce_clean", "mask_loss")}
        self.acc_adv = tf.keras.metrics.CategoricalAccuracy(name="acc_adv")
        self.acc = tf.keras.metrics.CategoricalAccuracy(name="accuracy")

    @property
    def metrics(self):
        return list(self.trackers.values()) + [self.acc_adv, self.acc]

    def call(self, inputs, training=None):
        return self.net(list(inputs)[:2], training=training)

    def logits(self, x):
        e = self.embed(x, training=False)
        w = tf.nn.l2_normalize(self.arcface.W, axis=0)
        return self.arcface.s * tf.matmul(tf.nn.l2_normalize(e, axis=1), w)

    def attack(self, image, y):
        """FGSM from a random start (steps = 1) or PGD with *steps* steps from a random start."""
        x = tf.clip_by_value(image + tf.random.uniform(tf.shape(image), -self.eps, self.eps), 0.0, 1.0)
        for _ in range(self.steps):
            with tf.GradientTape() as tape:
                tape.watch(x)
                loss = margin_loss(self.logits(x), y)
            step = self.alpha * tf.sign(tape.gradient(loss, x))
            x = image + tf.clip_by_value(x - image + step, -self.eps, self.eps)
            x = tf.clip_by_value(x, 0.0, 1.0)
        return tf.stop_gradient(x)

    def _forward(self, image, label, x, training):
        """(probs, ce, mask kl) of one batch of images *image*; x holds the mask targets and weights."""
        if self.with_mask:
            probs, maps = self.maps_model([image, label], training=training)
            mask = mask_kl(x[2], maps, x[3])
        else:
            probs, mask = self.net([image, label], training=training), tf.constant(0.0)
        ce = self.ce_fn(label, probs)
        if self.net.losses:
            ce = ce + tf.add_n(self.net.losses)
        return probs, ce, mask

    def train_step(self, data):
        x, y, _ = tf.keras.utils.unpack_x_y_sample_weight(data)
        image, label = x[0], x[1]
        x_adv = self.attack(image, y)
        with tf.GradientTape() as tape:
            probs_adv, ce_adv, mask = self._forward(x_adv, label, x, training=True)
            total = ce_adv + self.mask_loss_weight * mask
            ce_clean = tf.constant(0.0)
            if self.clean_weight > 0:
                _, ce_clean, mask_c = self._forward(image, label, x, training=True)
                total = (1 - self.clean_weight) * total + self.clean_weight * (ce_clean + self.mask_loss_weight * mask_c)
        self.optimizer.minimize(total, self.net.trainable_variables, tape=tape)
        for k, v in (("loss", total), ("ce_adv", ce_adv), ("ce_clean", ce_clean), ("mask_loss", mask)):
            self.trackers[k].update_state(v)
        self.acc_adv.update_state(y, probs_adv)       # with the margin, as 03's training accuracy
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        x, y, _ = tf.keras.utils.unpack_x_y_sample_weight(data)
        probs, ce, mask = self._forward(x[0], x[1], x, training=False)
        self.trackers["loss"].update_state(ce + self.mask_loss_weight * mask)
        self.trackers["ce_clean"].update_state(ce)
        self.trackers["mask_loss"].update_state(mask)
        self.acc.update_state(y, tf.nn.softmax(self.logits(x[0])))   # margin-free: real inference
        return {m.name: m.result() for m in self.metrics}

    def save(self, filepath, *args, **kwargs):
        return self.net.save(filepath, *args, **kwargs)

    def save_weights(self, filepath, *args, **kwargs):
        return self.net.save_weights(filepath, *args, **kwargs)

    def get_weights(self):
        return self.net.get_weights()

    def set_weights(self, weights):
        return self.net.set_weights(weights)


class RobustValidation(Callback):
    """After every epoch: clean / FGSM / PGD accuracy on a fixed validation subset; saves the best epoch
    by PGD accuracy (atomically) and keeps the best value in *state_path* for a resumed run."""

    def __init__(self, net, images, labels, eps, pgd_steps, ckpt, state_path, batch_size=32, abort_below=0.0):
        super().__init__()
        self.abort_below, self.aborted = abort_below, False
        self.net, self.images, self.labels = net, images, labels
        self.eps, self.pgd_steps, self.ckpt, self.state_path, self.bs = eps, pgd_steps, ckpt, state_path, batch_size
        self.state = {"best": -1.0, "best_key": [-1.0, -1.0, -1.0], "best_epoch": None, "epochs": {}}
        if os.path.exists(state_path):
            with open(state_path) as f:
                self.state = json.load(f)
            if not os.path.exists(ckpt):
                print(f"WARNING: {ckpt} not found: the next epoch writes a new best checkpoint")
                self.state["best"], self.state["best_key"] = -1.0, [-1.0, -1.0, -1.0]
            print(f"resumed: best val_pgd_acc {self.state['best']:.4f} at epoch {self.state['best_epoch']}")
        self.t0 = time.time()

    def accuracy(self, attack=None):
        ok = 0
        for i in range(0, len(self.images), self.bs):
            x, y = self.images[i:i + self.bs], self.labels[i:i + self.bs]
            if attack == "fgsm":
                x = fgsm(x, self.net, self.eps, label=y)
            elif attack == "pgd":
                x = pgd(x, self.net, self.eps, label=y, steps=self.pgd_steps, seed=i)
            ok += int((predict_labels(self.net, x) == y).sum())
        return ok / len(self.images)

    def on_train_begin(self, logs=None):
        self.t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        t = time.time()
        clean, f, p = self.accuracy(), self.accuracy("fgsm"), self.accuracy("pgd")
        logs = logs if logs is not None else {}
        logs.update({"val_clean_acc": clean, "val_fgsm_acc": f, "val_pgd_acc": p, "co_gap": f - p})
        print(f"\nepoch {epoch + 1}: validation subset ({len(self.images)} images, eps {self.eps * 255:g}/255) "
              f"clean {clean:.4f} | FGSM {f:.4f} | PGD-{self.pgd_steps} {p:.4f} ({time.time() - t:.0f} s)", flush=True)
        if f - p > 0.2:
            print(f"WARNING: FGSM accuracy exceeds PGD accuracy by {f - p:.2f}: likely catastrophic overfitting; "
                  "the saved model stays the best epoch by PGD accuracy", flush=True)
        if p == 0 and epoch >= 2:
            print("WARNING: PGD accuracy is still 0 after 3 epochs: the model is not becoming robust", flush=True)
        if epoch == 0 and clean < self.abort_below:
            print(f"ABORT: clean validation accuracy {clean:.4f} after epoch 1 is below {self.abort_below}: the training "
                  "has destroyed the model; stopping here", flush=True)
            self.aborted = True
            self.model.stop_training = True
        key = [p, f, clean]
        if key > self.state.get("best_key", [self.state["best"], -1.0, -1.0]):
            save_inference_model(self.net, self.ckpt)
            self.state.update(best=p, best_key=key, best_epoch=epoch + 1)
            print(f"best so far: saved {self.ckpt}", flush=True)
        self.state["epochs"][str(epoch)] = {"clean": clean, "fgsm": f, "pgd": p,
                                            "minutes": (time.time() - self.t0) / 60}
        os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
        with open(self.state_path + ".tmp", "w") as fh:
            json.dump(self.state, fh, indent=1)
        os.replace(self.state_path + ".tmp", self.state_path)


def validation_subset(gen, n):
    """The first *n* images (and class indices) of a validation generator in file order."""
    xs, ys = [], []
    for i in range(len(gen)):
        (x, y, *_), _ = gen[i]
        xs.append(x)
        ys.append(y.argmax(1))
        if sum(len(a) for a in xs) >= n:
            break
    return np.concatenate(xs)[:n].astype(np.float32), np.concatenate(ys)[:n].astype(np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init-ckpt", required=True, help="checkpoint trained by 03 to start from")
    ap.add_argument("--class-index", required=True, help="class_index_<tag>.json of --init-ckpt")
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--n-classes", type=int, required=True)
    ap.add_argument("--cfg", default=os.path.join(REPO, "configs", "anatomy.yml"))
    ap.add_argument("--masks", default=None, help="masks64_<tag>.npz: needed when --init-ckpt is an attn_mask model")
    ap.add_argument("--mask-loss-weight", type=float, default=None, help="default: anatomy.mask_loss_weight of --cfg")
    ap.add_argument("--allow-missing-masks", action="store_true")
    ap.add_argument("--eps-levels", type=float, default=2.0, help="training budget in 8-bit levels (2 = 2/255)")
    ap.add_argument("--alpha-factor", type=float, default=1.25, help="FGSM step = factor x eps (Wong et al.: 1.25)")
    ap.add_argument("--attack-steps", type=int, default=1,
                    help="1: FGSM from a random start (fast adversarial training); K > 1: PGD with K steps")
    ap.add_argument("--train-all-layers", action="store_true",
                    help="make every layer trainable (03's checkpoints train only from fine_tune_at on)")
    ap.add_argument("--keep-bn-frozen", action="store_true",
                    help="with --train-all-layers: BatchNormalization layers stay untrainable (inference mode)")
    ap.add_argument("--abort-clean-below", type=float, default=0.0,
                    help="stop after epoch 1 if clean validation accuracy is below this")
    ap.add_argument("--clean-weight", type=float, default=0.0, help="weight of the clean loss (0: adversarial only)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lr-drops", default="4,6", help="epochs (1-based) after which the learning rate is x 0.2")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--val-images", type=int, default=512)
    ap.add_argument("--val-pgd-steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--verbose", type=int, default=2)
    ap.add_argument("--out-dir", default="/kaggle/working/trained_models")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    for g in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception as e:
            print("memory growth:", e)
    print("TF", tf.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"))
    tf.keras.utils.set_random_seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = os.path.join(args.out_dir, f"Xception_ArcFace_{args.tag}.keras")
    run_path = os.path.join(args.out_dir, f"run_{args.tag}.json")
    log_path = os.path.join(args.out_dir, f"log_{args.tag}.csv")
    backup_dir = os.path.join(args.out_dir, f"backup_{args.tag}")
    state_path = os.path.join(backup_dir, "state.json")
    results_path = os.path.join(args.out_dir, f"results_{args.tag}.json")
    if args.resume and os.path.exists(run_path) and os.path.exists(results_path):
        with open(run_path) as f:
            if json.load(f).get("finished"):
                print(f"{run_path}: run '{args.tag}' has finished, nothing to do")
                return

    cfg = load_cfg(args.cfg)
    cfg["model"]["n_classes"] = args.n_classes
    if args.batch_size:
        cfg["training"]["batch_size"] = args.batch_size
    bs, size = cfg["training"]["batch_size"], tuple(cfg["data"]["target_size"])

    net = load_checkpoint(args.init_ckpt)
    arch = model_arch(net)
    print(f"starting model: {args.init_ckpt} ({arch}, {net.count_params():,} parameters)")
    if arch in MASK_LOSS_ARCHS and not args.masks:
        raise SystemExit(f"{arch} trains with its mask loss: pass --masks masks64_<tag>.npz")
    if arch not in MASK_LOSS_ARCHS and args.masks:
        raise SystemExit(f"--masks is used only for {MASK_LOSS_ARCHS}, the starting model is {arch}")

    classes = T03.class_list(args.split_dir)
    assert len(classes) == args.n_classes, f"--n-classes {args.n_classes} but found {len(classes)} class folders"
    with open(args.class_index) as f:
        index = json.load(f)
    expected = {c: i for i, c in enumerate(classes)}
    if index != expected:
        raise SystemExit(f"{args.class_index} does not match the class folders of {args.split_dir}")

    aug = ImageDataGenerator(rescale=1.0 / 255, rotation_range=10, width_shift_range=0.1,
                             height_shift_range=0.1, horizontal_flip=True, brightness_range=[0.8, 1.2])
    plain = ImageDataGenerator(rescale=1.0 / 255)
    mask_weight = None
    if arch in MASK_LOSS_ARCHS:
        settings = anatomy_settings(cfg)
        mask_weight = settings["mask_loss_weight"] if args.mask_loss_weight is None else args.mask_loss_weight
        table = MaskTable(args.masks)
        margs = argparse.Namespace(split_dir=args.split_dir, reshuffle=True, arch=arch,
                                   allow_missing_masks=args.allow_missing_masks)
        train_gen, val_gen, test_gen = T03.masked_generators(margs, table, settings, classes, aug, plain, bs, size)
    else:
        mk = lambda split, dg, rs: T03.ClassListDataGen(os.path.join(args.split_dir, split), dg, classes,  # noqa: E731
                                                         batch_size=bs, target_size=size, reshuffle=rs)
        train_gen, val_gen, test_gen = mk("train", aug, True), mk("validation", plain, False), mk("test", plain, False)
    print(f"train/val/test images: {train_gen.generator.samples}/{val_gen.generator.samples}/"
          f"{test_gen.generator.samples}")

    eps = args.eps_levels / 255.0
    if args.train_all_layers:
        for layer in net.layers:
            layer.trainable = not (args.keep_bn_frozen and isinstance(layer, tf.keras.layers.BatchNormalization))
    n_train = sum(int(np.prod(v.shape)) for v in net.trainable_variables)
    print(f"trainable parameters: {n_train:,} of {net.count_params():,}"
          + ((" (all layers but batch norm)" if args.keep_bn_frozen else " (all layers)") if args.train_all_layers
             else " (as the starting checkpoint: from fine_tune_at on)"))
    alpha = args.alpha_factor * eps if args.attack_steps == 1 else 2.5 * eps / args.attack_steps
    trainer = AdvTrainer(net, eps, alpha, args.clean_weight, mask_weight, steps=args.attack_steps)
    trainer.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr))
    print(f"adversarial training ({'FGSM, random start' if args.attack_steps == 1 else f'PGD-{args.attack_steps}'}): "
          f"eps {args.eps_levels:g}/255, step {alpha * 255:.3g}/255, clean weight "
          f"{args.clean_weight:g}, mask loss weight {mask_weight}, lr {args.lr:g} (x0.2 after epochs {args.lr_drops})")

    drops = [int(d) for d in args.lr_drops.split(",") if d.strip()]
    schedule = LearningRateScheduler(lambda epoch, lr: args.lr * 0.2 ** sum(epoch >= d for d in drops))
    val_x, val_y = validation_subset(val_gen, args.val_images)
    resumed = args.resume and T03.backup_exists(backup_dir)
    if not resumed and os.path.exists(state_path):
        os.remove(state_path)
    robust = RobustValidation(net, val_x, val_y, eps, args.val_pgd_steps, ckpt, state_path, batch_size=bs,
                              abort_below=args.abort_clean_below)
    callbacks = [schedule, robust, CSVLogger(log_path, append=resumed)]
    if args.resume:
        callbacks.append(BackupAndRestore(backup_dir, delete_checkpoint=False))
    shutil.copyfile(args.class_index, os.path.join(args.out_dir, f"class_index_{args.tag}.json"))

    t0 = time.time()
    trainer.fit(train_gen, validation_data=val_gen, epochs=args.epochs, callbacks=callbacks, verbose=args.verbose)
    minutes = (time.time() - t0) / 60
    log = pd.read_csv(log_path).drop_duplicates("epoch", keep="last").sort_values("epoch")
    log.to_csv(log_path, index=False)

    commit, dirty = T03.git_state()
    record = {"tag": args.tag, "finished": True, "git_commit": commit, "git_dirty": dirty, "argv": sys.argv,
              "args": vars(args), "arch": arch, "init_ckpt": args.init_ckpt,
              "init_ckpt_sha256": T03.file_sha256(args.init_ckpt), "method": ("FGSM, random start" if args.attack_steps == 1 else
              f"PGD-{args.attack_steps}, random start") + ", margin loss on margin-free logits", "eps": eps, "alpha": alpha,
              "attack_steps": args.attack_steps, "train_all_layers": args.train_all_layers,
              "keep_bn_frozen": args.keep_bn_frozen, "aborted": robust.aborted, "clean_weight": args.clean_weight,
              "mask_loss_weight": mask_weight, "epochs_run": int(len(log)), "best_epoch": robust.state["best_epoch"],
              "best_val_pgd_acc": robust.state["best"], "minutes_this_session": round(minutes, 1),
              "per_epoch": robust.state["epochs"], "checkpoint": ckpt,
              "checkpoint_sha256": T03.file_sha256(ckpt), "versions": T03.package_versions()}
    T03.write_json(run_path, record)
    shutil.rmtree(backup_dir, ignore_errors=True)

    best = load_checkpoint(ckpt)
    acc_free, _ = T03.accuracies(best, test_gen, args.n_classes)
    res = {"tag": args.tag, "test_acc_margin_free": acc_free, "best_epoch": robust.state["best_epoch"],
           "best_val_pgd_acc": robust.state["best"], "checkpoint": ckpt}
    T03.write_json(results_path, res)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()