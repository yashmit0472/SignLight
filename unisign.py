"""Local inference for the published Uni-Sign How2Sign pose checkpoint."""

import importlib.util
import sys

import cv2
import numpy as np

from sentence_features import landmark_motion
from signlight import ARTIFACTS


ASSETS = ARTIFACTS / "unisign"
CHECKPOINT = ASSETS / "how2sign.pth"
READY = ASSETS / "ready.json"
POSE_POINTS = 133
FEATURE_DIM = POSE_POINTS * 3
BODY = [0, *range(3, 11)]
FACE = [*range(23, 40, 2), *range(83, 91), 53]
HANDS = (slice(91, 112), slice(112, 133))


def available():
    return READY.is_file() and all((ASSETS / part).is_file() for part in (
        CHECKPOINT.name, "config.json", "spiece.model", "detector.onnx", "pose-compact.onnx",
        "stgcn_layers/__init__.py", "stgcn_layers/gcn_utils.py", "stgcn_layers/stgcn_block.py"
    ))


def pose_parts(clip):
    body = clip[:, BODY].copy()
    valid = body[..., 2] > .3
    if valid.sum() < 4:
        return None
    coordinates = body[valid, :2]
    low, high = coordinates.min(axis=0), coordinates.max(axis=0)
    scale = (high - low).max()
    if scale <= 1e-5:
        return None
    body[..., :2] = (body[..., :2] - (low + high) / 2) * (2 / scale)
    parts = {"body": body}
    for name, points, anchor in (("left", HANDS[0], 0), ("right", HANDS[1], 0), ("face_all", FACE, -1)):
        part = clip[:, points].copy()
        part[..., :2] = (part[..., :2] - part[:, anchor, None, :2]) / scale
        parts[name] = part
    for part in parts.values():
        np.clip(part, -1, 1, out=part)
        part[part[..., 2] <= .3] = 0
    return parts


def visible_hands(clip):
    return (clip[..., 91:112, 2].mean(axis=-1) > .3) | (clip[..., 112:133, 2].mean(axis=-1) > .3)


def hand_motion(clip):
    """Measure fingertip and wrist travel relative to the signer's shoulders."""
    shoulders = clip[:, [5, 6]]
    width = np.linalg.norm(shoulders[:, 0, :2] - shoulders[:, 1, :2], axis=1)
    body = (shoulders[..., 2].min(axis=1) > .35) & (width > .035)
    center = shoulders[..., :2].mean(axis=1)
    points = clip[:, [side.start + tip for side in HANDS for tip in (0, 4, 8, 12, 16, 20)]].copy()
    points[..., :2] = (points[..., :2] - center[:, None]) / np.maximum(width[:, None, None], .035)
    points[~body, :, 2] = 0
    return landmark_motion(points)


def resample_poses(clip, times):
    times = np.asarray(times, dtype=np.float64)
    targets = np.arange(times[0], times[-1] + 1e-6, 1 / 24)
    if len(targets) > 240:
        targets = np.linspace(times[0], times[-1], 240)
    right = np.searchsorted(times, targets).clip(1, len(times) - 1)
    left = right - 1
    weight = np.clip((targets - times[left]) / (times[right] - times[left]), 0, 1).astype(np.float32)[:, None, None]
    frames = clip[left] * (1 - weight) + clip[right] * weight
    frames[np.minimum(abs(targets - times[left]), abs(times[right] - targets)) > .22] = 0
    return frames


class PoseTracker:
    def __init__(self):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self.detector = ort.InferenceSession(str(ASSETS / "detector.onnx"), options, providers=["CPUExecutionProvider"])
        self.estimator = ort.InferenceSession(str(ASSETS / "pose-compact.onnx"), options, providers=["CPUExecutionProvider"])

    @staticmethod
    def run(session, frame):
        values = np.ascontiguousarray(frame.transpose(2, 0, 1)[None], dtype=np.float32)
        return session.run(None, {session.get_inputs()[0].name: values})

    def detect(self, frame):
        height, width = frame.shape[:2]
        ratio = 416 / max(height, width)
        scaled = cv2.resize(frame, (int(width * ratio), int(height * ratio)))
        padded = np.full((416, 416, 3), 114, dtype=np.uint8)
        padded[:scaled.shape[0], :scaled.shape[1]] = scaled
        boxes = self.run(self.detector, padded)[0][0]
        if boxes.shape[-1] != 5:
            raise RuntimeError("Unexpected output from the Uni-Sign person detector.")
        boxes = boxes[boxes[:, 4] > .3, :4] / ratio
        if len(boxes):
            sizes = boxes[:, 2:] - boxes[:, :2]
            box = boxes[np.argmax(sizes.prod(axis=-1))]
        else:
            box = np.array([0, 0, width, height], dtype=np.float32)
        center = (box[:2] + box[2:]) * .5
        crop_width, crop_height = (box[2:] - box[:2]) * 1.25
        crop_width = max(crop_width, .75 * crop_height, 1)
        crop = np.array([crop_width, crop_width / .75], dtype=np.float32)
        target = np.array([192, 256], dtype=np.float32)
        factor = target / crop
        offset = target / 2 - center * factor
        mapping = np.array([[factor[0], 0, offset[0]], [0, factor[1], offset[1]]], dtype=np.float32)
        image = cv2.warpAffine(frame, mapping, (192, 256))
        image = (image.astype(np.float32) - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
        x, y = self.run(self.estimator, image)
        points = np.column_stack((x[0].argmax(axis=-1), y[0].argmax(axis=-1))).astype(np.float32) / 2
        confidence = np.minimum(x[0].max(axis=-1), y[0].max(axis=-1))
        points = (points / target * crop + center - crop / 2) / [width, height]
        return np.column_stack((points, confidence)).astype(np.float32)


def load_graph():
    name = "_signlight_unisign_graph"
    if name not in sys.modules:
        folder = ASSETS / "stgcn_layers"
        spec = importlib.util.spec_from_file_location(name, folder / "__init__.py",
                                                       submodule_search_locations=[str(folder)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def english_vocabulary(tokenizer):
    punctuation = "▁’‘“”–—…°"
    selected = {0, 1, 2, *tokenizer.encode("Translate sign language video to English: ")}
    for token in range(tokenizer.sp_model.get_piece_size()):
        piece = tokenizer.sp_model.id_to_piece(token)
        if (token < 55_000 or len(piece) <= 2) and all(char.isascii() or char in punctuation for char in piece):
            selected.add(token)
    return sorted(selected)


def float_cpu(tensor, torch):
    if tensor is None or tensor.dtype != torch.bfloat16:
        return tensor
    # Expand the bit pattern without relying on a CPU bfloat16 cast kernel.
    bits = tensor.detach().contiguous().view(torch.int16).numpy().astype(np.uint32)
    np.left_shift(bits, 16, out=bits)
    return torch.from_numpy(bits.view(np.float32))


def quantize_cpu(model, torch):
    linear = torch.ao.nn.quantized.dynamic.Linear
    # Pack one matrix at a time to avoid holding a full float32 copy of mT5.
    with torch.no_grad():
        for name, layer in list(model.mt5_model.named_modules()):
            if not isinstance(layer, torch.nn.Linear):
                continue
            weight = float_cpu(layer.weight, torch)
            observer = torch.ao.quantization.default_dynamic_qconfig.weight()
            observer(weight)
            scale, zero_point = observer.calculate_qparams()
            quantized = torch.quantize_per_tensor(weight, float(scale[0]), int(zero_point[0]), torch.qint8)
            packed = linear(layer.in_features, layer.out_features, layer.bias is not None)
            packed.set_weight_bias(quantized, float_cpu(layer.bias, torch))
            parent, _, attribute = name.rpartition(".")
            setattr(model.mt5_model.get_submodule(parent), attribute, packed)
        model._apply(lambda tensor: float_cpu(tensor, torch))


class Translator:
    def __init__(self, beams=3, checkpoint=CHECKPOINT):
        import torch
        from torch import nn
        from transformers import MT5Config, MT5ForConditionalGeneration, T5Tokenizer

        self.torch = torch
        self.beams = beams
        self.device = torch.device("cpu")
        if torch.cuda.is_available():
            try:
                torch.empty(1, device="cuda")
            except RuntimeError:
                pass
            else:
                self.device = torch.device("cuda")
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        graph = load_graph()
        modes = ("body", "left", "right", "face_all")
        adjacency = {
            name: torch.as_tensor(graph.Graph(layout=name, strategy="distance", max_hop=1).A, dtype=torch.float32)
            for name in modes
        }
        self.tokenizer = T5Tokenizer.from_pretrained(ASSETS, local_files_only=True, legacy=False)
        self.vocabulary = None
        config = MT5Config.from_pretrained(ASSETS, local_files_only=True)
        state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)["model"]
        if self.device.type == "cpu":
            self.vocabulary = english_vocabulary(self.tokenizer)
            def selected_rows(weight):
                values = weight.detach().view(torch.int16).numpy()[self.vocabulary]
                return torch.from_numpy(values).view(torch.bfloat16)

            embedding = selected_rows(state["mt5_model.shared.weight"])
            for name in ("shared.weight", "encoder.embed_tokens.weight", "decoder.embed_tokens.weight"):
                state[f"mt5_model.{name}"] = embedding
            state["mt5_model.lm_head.weight"] = selected_rows(state["mt5_model.lm_head.weight"])
            config.vocab_size = len(self.vocabulary)

        model = nn.Module()
        model.proj_linear = nn.ModuleDict()
        model.gcn_modules = nn.ModuleDict()
        model.fusion_gcn_modules = nn.ModuleDict()
        with torch.device("meta"):
            for name, matrix in adjacency.items():
                model.proj_linear[name] = nn.Linear(3, 64)
                channels = matrix.size(0)
                spatial, width = graph.get_stgcn_chain(64, "spatial", (1, channels), matrix.clone(), True)
                temporal, _ = graph.get_stgcn_chain(width, "temporal", (5, channels), matrix.clone(), True)
                model.gcn_modules[name] = spatial
                model.fusion_gcn_modules[name] = temporal
            model.proj_linear["left"] = model.proj_linear["right"]
            model.gcn_modules["left"] = model.gcn_modules["right"]
            model.fusion_gcn_modules["left"] = model.fusion_gcn_modules["right"]
            model.part_para = nn.Parameter(torch.empty(1024))
            model.pose_proj = nn.Linear(1024, 768)
            model.mt5_model = MT5ForConditionalGeneration(config)
        model.load_state_dict(state, strict=True, assign=True)
        del state
        if self.device.type == "cuda":
            model.to(device=self.device, dtype=torch.float16)
        else:
            quantize_cpu(model, torch)
        self.model = model.eval()
        prompt = self.tokenizer("Translate sign language video to English: ", return_tensors="pt")["input_ids"]
        if self.vocabulary is not None:
            remap = {original: compact for compact, original in enumerate(self.vocabulary)}
            prompt = torch.tensor([[remap[token] for token in prompt[0].tolist()]])
        with torch.inference_mode():
            self.prompt = self.model.mt5_model.encoder.embed_tokens(prompt.to(self.device))

    def inputs(self, clip):
        parts = pose_parts(clip)
        if parts is None:
            return None
        torch, model = self.torch, self.model
        with torch.inference_mode():
            streams = []
            for name, coordinates in parts.items():
                values = torch.from_numpy(coordinates).unsqueeze(0).to(
                    device=self.device, dtype=model.proj_linear[name].weight.dtype
                )
                projected = model.proj_linear[name](values).permute(0, 3, 1, 2)
                spatial = model.gcn_modules[name](projected)
                if name == "body":
                    body = spatial
                else:
                    anchor = {"left": -2, "right": -1, "face_all": 0}[name]
                    spatial = spatial + body[..., anchor, None]
                encoded = model.fusion_gcn_modules[name](spatial)
                streams.append(encoded.mean(dim=-1).transpose(1, 2))
            pose = model.pose_proj(torch.cat(streams, dim=-1) + model.part_para)
            return torch.cat((self.prompt, pose), dim=1)

    def generate(self, inputs, penalty=1.0, candidates=1, token_bias=None):
        from transformers import LogitsProcessorList

        processors = LogitsProcessorList()
        if token_bias is not None:
            processors.append(lambda input_ids, scores: scores + token_bias)
        with self.torch.inference_mode():
            return self.model.mt5_model.generate(
                inputs_embeds=inputs, attention_mask=self.torch.ones(
                    inputs.shape[:2], dtype=self.torch.long, device=self.device
                ),
                max_new_tokens=48, num_beams=self.beams, no_repeat_ngram_size=3,
                length_penalty=penalty, num_return_sequences=candidates,
                logits_processor=processors,
            )

    def decode(self, output):
        tokens = output.tolist()
        if self.vocabulary is not None:
            tokens = [self.vocabulary[token] for token in tokens]
        return self.tokenizer.decode(tokens, skip_special_tokens=True).strip()

    def score_candidates(self, inputs, tokens):
        torch = self.torch
        engine = self.model.mt5_model
        with torch.inference_mode():
            encoded = engine.encoder(inputs_embeds=inputs).last_hidden_state.expand(len(tokens), -1, -1)
            result = engine(encoder_outputs=(encoded,), decoder_input_ids=tokens[:, :-1], use_cache=False)
            target = tokens[:, 1:]
            valid = target.ne(engine.config.pad_token_id)
            scores = result.logits.float().log_softmax(dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
            return ((scores * valid).sum(1) / valid.sum(1).clamp_min(1)).cpu().numpy()

    def profiles(self, clip):
        """Compare changes without using the test transcript to generate candidates."""
        labels = ("original", "shorter", "half_rate", "contrastive")
        inputs = self.inputs(clip)
        if inputs is None:
            return dict.fromkeys(labels, "")
        normal = self.generate(inputs, candidates=self.beams)
        shorter = self.generate(inputs, penalty=.45)[0]
        reduced = self.inputs(clip[::2])
        slowed = self.generate(reduced)[0] if reduced is not None else normal[0]
        pool = self.torch.nn.utils.rnn.pad_sequence([*normal, shorter, slowed], batch_first=True)
        static = inputs[:, len(self.prompt[0]):].mean(dim=1, keepdim=True)
        reference = self.torch.cat((self.prompt, static.expand(-1, 4, -1)), dim=1)
        full_scores = self.score_candidates(inputs, pool)
        prior = self.score_candidates(reference, pool)
        grounded = pool[np.argmax(full_scores + .35 * (full_scores - prior))]
        return {
            "original": self.decode(normal[0]),
            "shorter": self.decode(shorter),
            "half_rate": self.decode(slowed),
            "contrastive": self.decode(grounded),
        }

    def translate(self, clip, profile="original"):
        if profile == "contrastive":
            return self.profiles(clip)[profile]
        inputs = self.inputs(clip[::2] if profile == "half_rate" else clip)
        penalty = .45 if profile == "shorter" else 1.0
        return self.decode(self.generate(inputs, penalty=penalty)[0]) if inputs is not None else ""

    def caption_scores(self, clip):
        inputs = self.inputs(clip)
        if inputs is None:
            return "", float("-inf"), float("-inf")
        tokens = self.generate(inputs)
        static = inputs[:, self.prompt.shape[1]:].mean(dim=1, keepdim=True)
        reference = self.torch.cat((self.prompt, static.expand(-1, 4, -1)), dim=1)
        conditional = float(self.score_candidates(inputs, tokens)[0])
        background = float(self.score_candidates(reference, tokens)[0])
        return self.decode(tokens[0]), conditional, conditional - background
