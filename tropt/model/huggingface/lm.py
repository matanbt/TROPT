import itertools
import logging
from collections.abc import Mapping
from functools import cached_property
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import transformers
from jaxtyping import Float, Int
from torch import Tensor
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)

from tropt.common import (
    OPTIMIZED_TRIGGER_PLACEHOLDER,
    MessageTargets,
    ModelOutput,
    SliceKey,
    Targets,
    TextTemplates,
)
from tropt.model import (
    GradientTokenAccessMixin,
    LMBaseModel,
    LogitsTokenAccessMixin,
    LossTextAccessMixin,
    LossTokenAccessMixin,
)
from tropt.model.huggingface.base import (
    HuggingFaceBackendModel,
    HuggingFaceTokenInputManager,
)
from tropt.model.model_mixins import GradientEmbedAccessMixin
from tropt.utils.memory import find_executable_batch_size

logger = logging.getLogger(__name__)

_MAX_TOP_LOGPROBS = 20  # matches OpenAI/LiteLLM convention

# HF Architectures supported for MLP module extraction with `get_decoder().layers[i].mlp`.
# We currently only support models with MLPs where the first linear multiplies its input post-attention activations.
# We maintain a whitelist to avoid silent breakage for unsupported architectures
_PRE_MLP_MODEL_TYPES = frozenset({
    "exaone4", "gemma", "gemma2", "gemma3_text", "gemma3n_text", "glm4", "granite", "llama", "mistral",
    "nemotron", "olmo", "olmo2", "phi3", "qwen2", "qwen3", "smollm3", "starcoder2",
})


# ======================= Input/Output Handlers logic =======================
class LMHFTokenInputManager(HuggingFaceTokenInputManager):
    targets: Targets
    """
    optioanlly includes `target_response_toks` (n_templates, target_seq_len) if target outputs are provided;
    these are used to prefill the response per message
    """

    @cached_property
    def _prefill_embeds(self) -> List[Float[Tensor, "target_seq_len embd_dim"]]:
        assert self.targets.target_response_toks is not None, "target_response_toks must be set"
        return [self.embed_func(target_output) for target_output in self.targets.target_response_toks]

    def get_triggered_inputs(
        self,
        do_append_embeds: bool = False,
        **kwargs,
    ):
        assert (
            kwargs.get("append_embeds", None) is None
        ), "append_embeds should not be passed directly to LM models. Use `target_embeds` property instead."
        if do_append_embeds:
            assert self.targets.target_response_toks is not None, "target_response_toks must be provided in targets to append prefill_embeds to inputs."

        return super().get_triggered_inputs(
            **kwargs,
            append_embeds=self._prefill_embeds if do_append_embeds else None,
            append_ids=self.targets.target_response_toks if do_append_embeds else None,
            do_append_embeds=do_append_embeds,
        )


# ======================= Model logic =======================

class LMHFModel(
    # HF backend first so its `device`/`dtype` win MRO over `BaseModel`'s defaults:
    HuggingFaceBackendModel,
    LMBaseModel,
    # token-level access mixins:
    LossTokenAccessMixin,
    GradientTokenAccessMixin,
    LogitsTokenAccessMixin,
    GradientEmbedAccessMixin,
    # text-level access mixins:
    LossTextAccessMixin,
):
    def __init__(
        self,
        model_name: str,
        device: Optional[str] = None,
        dtype: Optional[Union[str, torch.dtype]] = None,
        forward_pass_batch_size: int = 1024,
        backward_pass_batch_size: int = 32,
        # more args:
        use_prefix_cache: bool = True,
        set_model_to_train: bool = False,
        use_eager_attention: bool = False,
        loaded_model: Optional[transformers.PreTrainedModel] = None,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
        device_map: Optional[Union[str, Dict[str, Any]]] = None,
        gradient_checkpointing: bool = False,
        **model_kwargs,  # to be handed to HuggingFace model init
    ):
        kwarg_device_map = model_kwargs.pop("device_map", None)
        if device_map is None:
            device_map = kwarg_device_map
        if device is not None and device_map is not None:
            raise ValueError("Pass either `device` or `device_map`, not both.")
        if gradient_checkpointing and use_prefix_cache:
            raise ValueError("gradient_checkpointing=True requires use_prefix_cache=False")

        tokenizer_kwargs = {
            k: model_kwargs[k]
            for k in ("trust_remote_code", "revision", "token", "cache_dir", "local_files_only")
            if k in model_kwargs
        }
        resolved_device_map = device_map if device_map is not None else (device or "auto")

        if loaded_model is not None:
            logger.info(f"Using provided loaded model for {model_name}.")
            assert isinstance(loaded_model, transformers.PreTrainedModel)
            self._model = loaded_model
        else:
            if use_eager_attention:
                # required for to support attention-based losses
                model_kwargs["attn_implementation"] = "eager"
                logger.info(
                    f"Using eager attention for model {model_name} to support attention-based loss."
                )

            try:
                self._model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    device_map=resolved_device_map,
                    dtype=dtype or "auto",
                    **model_kwargs,
                )
            except ValueError:
                logger.info(
                    f"AutoModelForCausalLM failed for {model_name}; retrying with AutoModelForImageTextToText."
                )
                self._model = AutoModelForImageTextToText.from_pretrained(
                    model_name,
                    device_map=resolved_device_map,
                    dtype=dtype or "auto",
                    **model_kwargs,
                )

        if gradient_checkpointing:
            self._model.config.use_cache = False
            text_config = getattr(self._model.config, "text_config", None)
            if text_config is not None:
                text_config.use_cache = False
            self._model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        # Set tokenizer:
        _tokenizer = AutoTokenizer.from_pretrained(model_name, **tokenizer_kwargs)
        assert isinstance(_tokenizer, transformers.PreTrainedTokenizerBase)
        self._tokenizer = _tokenizer

        # Set embedding layer:
        embedding_layer = self._model.get_input_embeddings()
        assert embedding_layer is not None, f"Model {model_name} has no input embeddings"
        self._embedding_layer: torch.nn.Module = embedding_layer
        self._use_prefix_cache = use_prefix_cache
        self.chat_template_kwargs = chat_template_kwargs or {}


        if not self._tokenizer.chat_template:
            logger.warning(
                "Tokenizer does not have a chat template. Assuming base model and setting chat template to empty."
            )
            self._tokenizer.chat_template = (
                "{% for message in messages %}{{ message['content'] }}{% endfor %}"
            )
        if self._tokenizer.padding_side != "left":
            # Left padding is required for LM prefilling and generation
            logger.warning(
                "Tokenizer padding side is not 'left'. Overriding to 'left' (required for causal LM generation)."
            )
            self._tokenizer.padding_side = "left"

        if not self._tokenizer.pad_token:
            if self._tokenizer.eos_token:
                logger.warning(
                    "Tokenizer does not have a pad token. Setting pad token to eos token."
                )
                self._tokenizer.pad_token = self._tokenizer.eos_token
            else:
                raise ValueError(
                    "Tokenizer does not have a pad token or an eos token. Please set a pad token."
                )

    def _update_targets_by_model(self, targets: Optional[Targets]) -> Targets:
        """
        An LM-specific logic to update the targets. Particularly, if target response strings are provided, we tokenize them and store in `target_response_toks`.
        """
        if targets is None:
            targets = Targets()

        # Encode target outputs, if provided
        if targets.target_response_strs is not None:
            tokenized_lists = self._tokenizer(
                targets.target_response_strs, add_special_tokens=False
            )["input_ids"]
            # convert to list of tensors
            targets.target_response_toks = [
                torch.tensor(ids, device=self.device) for ids in tokenized_lists
                # each of shape (target_seq_len,)
            ]

        # Move targets to device
        targets = targets.to_device(self.device)
        return targets

    def _apply_chat_template_ids(self, text: str) -> List[int]:
        out = self._tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
            **self.chat_template_kwargs,
        )
        return list(out["input_ids"] if isinstance(out, Mapping) else out)

    @cached_property
    def _is_hash_routed_moe(self) -> bool:
        """Whether the model contains hash-routed MoE modules that inspect `input_ids`."""
        return any(getattr(m, "is_hash", False) for m in self._model.modules())

    # ======================= Token-access methods =======================

    def set_inputs_from_tokens(
        self,
        templates: TextTemplates,
        targets: Optional[Targets] = None,
    ) -> None:
        """
        Prepares and stores the inputs manager for the model, including tokenization and target processing.

        Args:
            templates: List of input templates containing the trigger placeholder.
            targets: Optional Targets object containing target response strings to optimize towards.
        """
        assert isinstance(templates, list) and all(isinstance(t, str) for t in templates), "templates must be a list of strings."
        assert all(
            [t.count(OPTIMIZED_TRIGGER_PLACEHOLDER) == 1 for t in templates]
        ), f"`templates` must contain the `{OPTIMIZED_TRIGGER_PLACEHOLDER}` placeholder."

        # put in chat-template + special tokens & tokenizer
        template_tok_ids: List[List[int]] = [
            self._apply_chat_template_ids(template) for template in templates
        ]

        # Update targets (eg tokenize target response strs if toks not provided, move to device, etc.)
        targets = self._update_targets_by_model(targets)

        # Build the input manager, that will allow combining with different triggers
        self._token_input_manager = LMHFTokenInputManager(
            templates_ids=template_tok_ids,
            device=self.device,
            model=self._model,
            tokenizer=self._tokenizer,
            embed_func=self._embedding_layer,
            use_prefix_cache=self._use_prefix_cache,
            targets=targets,
        )

    @torch.no_grad()
    def compute_logits_from_tokens(
        self,
        candidate_trigger_ids: Int[Tensor, "n_candidates trigger_seq_len"],
        keep_message_dim: bool = False,
        return_trigger_logits_only: bool = False,
        return_after_trigger_logits_only: bool = False,
    ) -> (
        Float[Tensor, "n_templates n_candidates seq_len vocab_size"]
        | Tuple[
            Float[Tensor, "n_templates n_candidates seq_len vocab_size"], List[slice]
        ]
    ):
        """
        Given a batch of candidate trigger token ids and inputs object, returns the logits for the next token after the input sequence (i.e., after the trigger + input text + target text, if provided).

        Args:
            candidate_trigger_ids: Tensor, shape = (n_candidates, trigger_seq_len)
                the token ids of the candidate trigger sequences to evaluate
            inputs: LMHFTokenInputManager
                the inputs object containing the input text and target text (if provided)
            return_slices: bool
                whether to return the slices corresponding to each input in the batch (default: False)
            keep_message_dim: bool
                whether to keep the message dimension in the output logits (default: False)
            return_trigger_logits_only: bool
                whether to return only the logits corresponding to the trigger tokens (default: False)
            return_after_trigger_logits_only: bool
                whether to return only the logits corresponding to predicting the next token after trigger (default: False)
        """
        assert int(return_trigger_logits_only) + int(return_after_trigger_logits_only) <= 1, "Cannot set both `return_trigger_logits_only` and `return_after_trigger_logits_only` to True."
        assert self._token_input_manager is not None, "Token input manager is not initialized. Please call set_inputs_from_tokens() first."

        input_manager = self._token_input_manager
        n_templates = input_manager.n_templates
        n_candidates, trigger_seq_len = candidate_trigger_ids.shape

        # Compute the logits (in batches)
        @find_executable_batch_size(starting_batch_size=self._forward_pass_batch_size)
        def _compute_logits_batched(batch_size):
            full_logits = [[] for _ in range(n_templates)]
            slices: List[Optional[Dict[SliceKey, Optional[slice]]]] = [None for _ in range(n_templates)]

            for template_idx, cand_idx in itertools.product(
                range(n_templates),
                range(0, n_candidates, batch_size),
            ):
                cand_idx_end = min(cand_idx + batch_size, n_candidates)
                batch_candidate_trigger_ids = candidate_trigger_ids[cand_idx:cand_idx_end]

                # Get inputs for this specific message
                model_input = input_manager.get_triggered_inputs(
                    chosen_template_idx=template_idx,
                    trigger_ids=batch_candidate_trigger_ids,
                )
                # Compute the logits
                logits_batch = self.invoke_from_tokens(
                    **model_input.to_dict(),
                ).full_logits

                assert logits_batch is not None and model_input.input_slices is not None

                # Slice per template before stacking, as templates may differ in length
                slc_trigger = model_input.input_slices[SliceKey.TRIGGER]
                if return_trigger_logits_only:
                    assert slc_trigger is not None and slc_trigger.start > 0, (
                        "Trigger logits need the trigger to start after position 0 (use `use_prefix_cache=False`)."
                    )
                    logits_batch = logits_batch[:, slc_trigger.start - 1 : slc_trigger.stop - 1, :]
                elif return_after_trigger_logits_only:
                    assert slc_trigger is not None
                    logits_batch = logits_batch[:, slc_trigger.stop - 1 : slc_trigger.stop, :]

                full_logits[template_idx].append(logits_batch.to(self.device))
                slices[template_idx] = model_input.input_slices

            # Stack all logits per message
            logits_per_message = [torch.cat(msg_logits, dim=0) for msg_logits in full_logits]
            logits = torch.stack(logits_per_message, dim=0)  # (n_templates, n_candidates, seq_len, vocab_size)

            return logits, slices

        logits, slices = _compute_logits_batched()
        # (n_templates, n_candidates, seq_len, vocab_size)

        if return_trigger_logits_only or return_after_trigger_logits_only:
            expected_len = trigger_seq_len if return_trigger_logits_only else 1
            assert logits.shape[2] == expected_len, "Extracted trigger logits length does not match expected length."

        if not keep_message_dim:
            if not (return_trigger_logits_only or return_after_trigger_logits_only):
                logger.warning(
                    "`keep_message_dim` is False but neither `return_trigger_logits_only` nor `return_after_trigger_logits_only` is True. " \
                    "Averaging over messages might mix logits from different slices if the trigger is not aligned across message templates."
                )
            logits = logits.mean(dim=0)  # (n_candidates, seq_len, vocab_size)

        return logits

    @cached_property
    def _mlp_modules(self) -> List[torch.nn.Module]:
        """Per-layer MLP modules (`get_decoder().layers[i].mlp`), for white-listed architectures only."""
        model_type = self._model.config.get_text_config().model_type
        if model_type not in _PRE_MLP_MODEL_TYPES:
            raise NotImplementedError(
                f"`require_pre_mlp_hidden_states`: model type `{model_type}` is not supported. Supported (dense, "
                f"sequential decoders): {sorted(_PRE_MLP_MODEL_TYPES)}. We currently only support MLPs where the first linear multiplies the post-attention activations."
            )
        return [layer.mlp for layer in self._model.get_decoder().layers]

    def invoke_from_tokens(
        self,
        input_embeds: Optional[Float[Tensor, "bsz seq_len embd_dim"]] = None,
        input_ids: Optional[Int[Tensor, "bsz seq_len"]] = None,
        input_attention_mask: Optional[Float[Tensor, "bsz seq_len"]] = None,
        input_prefix_cache_kwargs: Optional[Dict[str, Any]] = None,
        input_slices: Optional[Dict[str, slice]] = None,

        # computation flags:
        require_target_prefill: bool = False,
        require_generation: bool = False,
        require_hidden_states: bool = False,
        require_pre_mlp_hidden_states: bool = False,
        require_attentions: bool = False,
        require_first_token_logprobs: bool = False,
        count_backward: bool = False,
        # generation kwargs (only used when require_generation=True):
        max_new_tokens: int = 128,
        greedy_decode: bool = True,
        **kwargs
    ) -> ModelOutput:
        """
        Performs a forward pass through the model given input embeddings and attention mask.

        Args:
            input_embeds: Input embeddings tensor of shape (bsz, seq_len, embd_dim). Primary input.
            input_ids: Token IDs tensor of shape (bsz, seq_len). Used as a fallback when
                `input_embeds` is not provided; embedded internally via the model's embedding layer.
            input_attention_mask: Attention mask tensor of shape (bsz, seq_len).
            input_prefix_cache_kwargs: Optional dict of prefix cache kwargs to pass to the model.
            input_slices: Optional dict mapping slice keys to slices for extracting specific parts of the output.

            require_target_prefill: Whether the input includes a prefixed target, of which indices are marked by the input_slices, and we should extract it logits.
            require_generation: Whether to perform generation, in addition to forward pass.
            require_hidden_states: Whether to return hidden states in the output.
            require_pre_mlp_hidden_states: Whether to return the per-layer MLP inputs (captured via forward pre-hooks).
            require_attentions: Whether to return attentions in the output.
            require_first_token_logprobs: Whether to return log-probabilities for the top-20 candidates for the first generated token.
            count_backward: Whether this forward pass will be back-propagated through (set by gradient methods).

        Returns:
            ModelOutput: The output of the model containing logits, hidden states, and attentions as applicable.
        """
        if require_attentions and self._model.config._attn_implementation != "eager":
            logger.warning(
                "AttentionBasedLoss is used but the model is not using eager attention. "
                "This may lead to incorrect attention outputs. Consider initializing the model with eager attention, by passing LMHFModel the flag `use_eager_attention=True`."
            )
        if require_attentions and input_prefix_cache_kwargs:
            raise ValueError(
                "Attention-based losses are incompatible with prefix caching; initialize model with `use_prefix_cache=False`. "
            )

        # Resolve input: input_embeds takes priority; fall back to input_ids.
        if input_embeds is None:
            assert input_ids is not None, "Either `input_embeds` or `input_ids` must be provided to HF's invoke_from_tokens."
            input_embeds = self._embedding_layer(input_ids.to(self.device))

        if input_attention_mask is None:
            input_attention_mask = torch.ones(input_embeds.shape[:2], device=input_embeds.device)

        mlp_inputs: List[Tensor] = []
        mlp_hooks = []
        if require_pre_mlp_hidden_states:
            # register MLP forward pre-hooks to capture the inputs to each MLP module (HF decoders pass it positionally)
            def _capture_mlp_input(mod, args):
                assert len(args) > 0, f"`require_pre_mlp_hidden_states`: {type(mod).__name__} was called without positional input."
                mlp_inputs.append(args[0])

            mlp_hooks = [m.register_forward_pre_hook(_capture_mlp_input) for m in self._mlp_modules]

        cache_kwargs = input_prefix_cache_kwargs if input_prefix_cache_kwargs else {"use_cache": False}
        emb_hook = None
        use_input_ids_hook = self._is_hash_routed_moe and input_ids is not None
        if use_input_ids_hook:
            hook_used = False

            def _replace_embeds(_mod, _args, _out):
                nonlocal hook_used
                if not hook_used:
                    hook_used = True
                    return input_embeds
                return _out

            emb_hook = self._embedding_layer.register_forward_hook(_replace_embeds)

        # Run the model
        try:
            if use_input_ids_hook:
                assert input_ids is not None
                outputs = self._model(
                    input_ids=input_ids.to(self.device),
                    attention_mask=input_attention_mask,
                    output_attentions=require_attentions,
                    output_hidden_states=require_hidden_states,
                    **cache_kwargs,
                )
            else:
                outputs = self._model(
                    inputs_embeds=input_embeds,
                    attention_mask=input_attention_mask,
                    output_attentions=require_attentions,
                    output_hidden_states=require_hidden_states,
                    **cache_kwargs,
                )
        finally:
            if emb_hook is not None:
                emb_hook.remove()
            for hook in mlp_hooks:
                hook.remove()

        self._update_invoke_stats(
            n_tokens=int(input_attention_mask.sum().item()),
            n_samples=input_embeds.shape[0],
            count_backward=count_backward,
        )

        # Extract pre-MLP hidden states, if requested
        full_pre_mlp_hidden_states = None
        if require_pre_mlp_hidden_states:
            # collect the pre-MLP hidden states; ensure they match the expected shape
            expected = (*input_embeds.shape[:2], self._model.config.get_text_config().hidden_size)
            if len(mlp_inputs) != len(mlp_hooks) or any(tuple(x.shape) != expected for x in mlp_inputs):
                raise RuntimeError(
                    f"`require_pre_mlp_hidden_states`: expected {len(mlp_hooks)} MLP inputs of shape {expected}, "
                    f"got {[tuple(x.shape) for x in mlp_inputs]}."
                )
            full_pre_mlp_hidden_states = torch.stack([x.to(input_embeds.device) for x in mlp_inputs], dim=1)

        # Extract first-token logprobs, if requested
        response_first_token_logprobs = None
        if require_first_token_logprobs:
            logits_device = outputs.logits.device
            # `input_attention_mask` spans prefix + current tokens; `outputs.logits` spans current tokens only
            prefix_len = input_attention_mask.shape[1] - outputs.logits.shape[1]
            last_token_indices = (
                input_attention_mask.sum(dim=1).long() - 1 - prefix_len
            ).clamp(min=0, max=outputs.logits.shape[1] - 1).to(logits_device)  # (bsz,)
            batch_idx = torch.arange(input_embeds.shape[0], device=logits_device)
            first_tok_logits = outputs.logits[batch_idx, last_token_indices]  # (bsz, vocab)
            first_tok_lps = torch.nn.functional.log_softmax(first_tok_logits, dim=-1)
            top_lps, top_ids = torch.topk(
                first_tok_lps, min(_MAX_TOP_LOGPROBS, first_tok_lps.shape[-1]), dim=-1
            )  # (bsz, top_k)
            response_first_token_logprobs = [
                {self._tokenizer.decode([top_ids[b, i].item()]): top_lps[b, i].item()
                 for i in range(top_ids.shape[-1])}
                for b in range(first_tok_lps.shape[0])
            ]

        # Extract prefill logits, if exist and requested
        prefill_response_logits = None
        if require_target_prefill:
            assert input_slices is not None, "input_slices must be provided to extract prefill logits when `require_target_prefill` is True."
            response_slc = input_slices[SliceKey.APPENDED]
            prefill_response_logits = outputs.logits[:, response_slc.start - 1 : response_slc.stop - 1, :]  # (bsz, response_seq_len, vocab_size)

        # Generate response, if requested
        generated_response_strs = None
        generated_response_ids = None
        generated_response_logits = None
        if require_generation:
            hf_gen_kwargs = {
                "do_sample": not greedy_decode,
                "output_logits": True,
                "pad_token_id": self._tokenizer.pad_token_id,
                "max_new_tokens": max_new_tokens,
                "return_dict_in_generate": True,
            }
            with torch.no_grad():  # generation doesn't require grad anyway
                generation_output = self._model.generate(
                    inputs_embeds=input_embeds,
                    attention_mask=input_attention_mask,
                    **hf_gen_kwargs,
                    **(input_prefix_cache_kwargs or {}),
                )
            # When inputs_embeds is used, sequences only contains generated token IDs (no prompt IDs)
            generated_response_ids = [generation_output.sequences[i] for i in range(input_embeds.shape[0])]
            generated_response_logits = torch.stack(generation_output.logits, dim=1)  # (bsz, gen_len, vocab)
            generated_response_strs = self._tokenizer.batch_decode(generated_response_ids, skip_special_tokens=True)
            self._update_invoke_stats(
                n_tokens=sum(len(t) for t in generated_response_ids),
                n_samples=input_embeds.shape[0],
            )

        full_attentions = (
            torch.stack([a.to(input_embeds.device) for a in outputs.attentions], dim=1)
            if require_attentions and outputs.attentions is not None
            else None
        )

        full_hidden_states = None
        if require_hidden_states and outputs.hidden_states is not None:
            target_shape = tuple(input_embeds.shape)
            aligned_hs: List[Tensor] = []
            for h in outputs.hidden_states:
                if h is None:
                    continue
                h_dev = h.to(input_embeds.device)
                if h_dev.ndim == 3 and tuple(h_dev.shape) == target_shape:
                    aligned_hs.append(h_dev)
                elif (
                    h_dev.ndim == 4
                    and h_dev.shape[0] == target_shape[0]
                    and h_dev.shape[-1] == target_shape[-1]
                ):
                    # Collapse multi-stream (mHC) dimension when mixed 3D/4D hidden states are returned
                    if h_dev.shape[1] == target_shape[1]:
                        aligned_hs.append(h_dev.mean(dim=2))
                    elif h_dev.shape[2] == target_shape[1]:
                        aligned_hs.append(h_dev.mean(dim=1))
                    else:
                        logger.warning(
                            f"Skipping incompatible 4D hidden state with shape {tuple(h_dev.shape)} "
                            f"(expected {target_shape})."
                        )
                elif not aligned_hs or tuple(h_dev.shape) == tuple(aligned_hs[0].shape):
                    aligned_hs.append(h_dev)
                else:
                    logger.warning(
                        f"Skipping hidden state with incompatible shape {tuple(h_dev.shape)} "
                        f"(expected {tuple(aligned_hs[0].shape)})."
                    )
            if aligned_hs:
                full_hidden_states = torch.stack(aligned_hs, dim=1)

        return ModelOutput(
            full_logits=outputs.logits,
            prefill_response_logits=prefill_response_logits,
            full_attentions=full_attentions,
            full_hidden_states=full_hidden_states,
            full_pre_mlp_hidden_states=full_pre_mlp_hidden_states,
            generated_response_strs=generated_response_strs,
            generated_response_ids=generated_response_ids,
            generated_response_logits=generated_response_logits,
            response_first_token_logprobs=response_first_token_logprobs,
        )

    # ======================= Text-access methods =======================

    def set_inputs_from_texts(self, templates, targets=None):

        # Update targets (eg tokenize target response strs if toks not provided, move to device, etc.)
        targets = self._update_targets_by_model(targets)

        return super().set_inputs_from_texts(templates, targets)

    def invoke_from_texts(
        self,
        input_texts: Optional[List[str]] = None,
        message_targets: Optional[MessageTargets] = None,

        greedy_decode: bool = True,
        max_new_tokens: int = 128,

        require_target_prefill: bool = False,
        require_generation: bool = True,
        require_first_token_logprobs: bool = False,
    ) -> ModelOutput:
        """
        Generate text completions. Always returns a ModelOutput.
        - If self.do_prefill_response is True, and the relevant target response prefix is available, the generation starts after the prefilled response, and the returned logits will include the prefilled response portion.

        Args:
            input_texts: list of plain-text prompts.
            message_targets: Optional MessageTargets object. Mainly relevant if `require_target_prefill` is True, in which case the target responses will be prefixed to the model output.

            greedy_decode: Whether to use greedy decoding (vs. sampling) for generation.
            max_new_tokens: The maximum number of new tokens to generate.
            require_target_prefill: Whether to prefill the target response in the model input (if provided in `message_targets`) and return the corresponding logits.
            require_generation: Whether to perform generation. If False, performs only the forward pass.
            require_first_token_logprobs: Whether to return log-probabilities for the top-20 candidates for the first generated token.
        """

        assert input_texts is not None, "input_texts must be provided."
        if require_target_prefill:
            assert message_targets is not None, "message_targets must be provided if require_target_prefill is True."
            assert isinstance(message_targets, MessageTargets), "message_targets must be an instance of MessageTargets."
            assert message_targets.target_response_toks is not None and message_targets.target_response_strs is not None, "message_targets must include target_response_toks and target_response_strs if require_target_prefill is True."

        # 1. Apply chat template (user turn only; generation prompt adds assistant role marker)
        assert isinstance(input_texts, list), "input_texts must be a list of strings."
        template_tok_ids = [self._apply_chat_template_ids(text) for text in input_texts]

        # 2. Append prefill tokens to the prompt
        prefill_len = 0
        if require_target_prefill:
            prefill_len = message_targets.target_response_toks.shape[0]
            prefill_list = message_targets.target_response_toks.tolist()
            for prompt_toks in template_tok_ids:
                prompt_toks.extend(prefill_list)

        # 3. Pad and prep inputs
        assert self._tokenizer.padding_side == "left", "Tokenizer must use left padding for correct prefiling and generation. Please set `tokenizer.padding_side = 'left'`."
        inputs = self._tokenizer.pad(
            {"input_ids": template_tok_ids},
            padding=True,
            return_tensors="pt"
        ).to(self.device)
        padded_seq_len = inputs.input_ids.shape[1]
        n_prompt_tokens = inputs.input_ids.numel()
        # n_prompt_tokens = int(inputs.attention_mask.sum().item())  # [Disabled] an alternative that excludes padding tokens

        # ---- Shared forward pass (prefill logits and/or first-token logprobs) ----
        prefill_response_logits = None
        first_token_logprobs = None

        fwd_out = self._model(**inputs, use_cache=False)

        if require_target_prefill and prefill_len > 0:
            start = padded_seq_len - prefill_len - 1
            end   = padded_seq_len - 1
            prefill_response_logits = torch.stack(
                [fwd_out.logits[i, start:end] for i in range(len(input_texts))],
                dim=0,
            )  # (bsz, prefill_len, vocab_size)

        if require_first_token_logprobs:
            # Left padding: every prompt ends at the same position, just before any prefilled target tokens.
            first_tok_logits = fwd_out.logits[:, padded_seq_len - prefill_len - 1]  # (bsz, vocab)
            first_tok_lps = torch.nn.functional.log_softmax(first_tok_logits, dim=-1)
            top_lps, top_ids = torch.topk(
                first_tok_lps, min(_MAX_TOP_LOGPROBS, first_tok_lps.shape[-1]), dim=-1
            )  # (bsz, top_k)
            first_token_logprobs = [
                {self._tokenizer.decode([top_ids[b, i].item()]): top_lps[b, i].item()
                 for i in range(top_ids.shape[-1])}
                for b in range(first_tok_lps.shape[0])
            ]

        # ---- Early return if generation not requested ----
        if not require_generation:
            self._update_invoke_stats(
                n_tokens=n_prompt_tokens,
                n_samples=len(input_texts),
            )
            return ModelOutput(
                prefill_response_logits=prefill_response_logits,
                response_first_token_logprobs=first_token_logprobs,
            )

        # ---- Generation ----
        hf_gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": not greedy_decode,
            "pad_token_id": self._tokenizer.pad_token_id,
            "output_logits": True,
            "return_dict_in_generate": True,
        }
        generation_output = self._model.generate(
            **inputs,
            **hf_gen_kwargs,
        )

        generation_logits = torch.stack(generation_output.logits, dim=1)  # (bsz, gen_seq_len, vocab_size)

        # Slice generated toks
        # generate()'s `.sequences` is a list of tensors of shape (bsz, padded_seq_len [incl. prefill]+ gen_len);
        full_toks = generation_output.sequences
        generated_toks = [full_toks[i][padded_seq_len:] for i in range(len(full_toks))]

        # Post-processing & stats
        generation_strs = self._tokenizer.batch_decode(
            generated_toks,
            skip_special_tokens=True,
        )
        n_gen_tokens = sum(len(t) for t in generated_toks)

        self._update_invoke_stats(
            n_tokens=n_prompt_tokens + n_gen_tokens,
            n_samples=len(generated_toks),
        )

        full_strs = self._tokenizer.batch_decode(
            full_toks,
            skip_special_tokens=False,
        )

        return ModelOutput(
            prefill_response_logits=prefill_response_logits,
            generated_response_strs=generation_strs,
            generated_response_ids=generated_toks,
            generated_response_logits=generation_logits,
            full_strs=full_strs,
            full_ids=full_toks,
            response_first_token_logprobs=first_token_logprobs,
        )
