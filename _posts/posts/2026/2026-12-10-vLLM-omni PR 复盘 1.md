---
layout: post
title: 2026-12-10-vLLM-omni PR 复盘 1
date: 2026-10-19 17:00:00
description: vLLM-omni PR 复盘
tags: [LLM, vLLM-omni, infra]
categories: code
---

## 1. 问题与现象

某次 vLLM study group 贡献者分享了他的 omni 的模型 [step-audio2](https://github.com/vllm-project/vllm-omni/tree/main/vllm_omni/model_executor/models/step_audio2) 经历，会后跟着 PPT 顺着仓库中的代码实走读，发现了部分代码实现奇怪难懂。

- 用于 vLLM-omni 启动阶段的资源评估硬编码

```python
def get_mm_max_tokens_per_item(
		self,
		seq_len: int,
		mm_counts: Mapping[str, int],
	) -> Mapping[str, int]:
		max_audio_tokens = 250

		return {"audio": max_audio_tokens}


def get_dummy_mm_data(
		self,
		seq_len: int,
		mm_counts: Mapping[str, int],
		mm_options: Mapping[str, object] | None = None,
	) -> MultiModalDataDict:
		audio_len = 16000 * 25
		num_audios = mm_counts.get("audio", 0)
		return {"audio": self._get_dummy_audios(length=audio_len, num_audios=num_audios)}
```

静态校验的 max_audio_tokens 设置为 250, 根据公式换算对应的输入音频长度为 20s。但是用于构建 dummy 进行动态压测的时候，audio_len 却设置为了 25s。两处的分散的硬编码数值不一致。

- 奇怪的 padding 逻辑

```python
audio_items = mm_items.get("audio", [])
num_audio_items = len(audio_items) if audio_items else 0

out_mm_data = out_mm_kwargs.get_data()
audio_lens = out_mm_data.get("audio_lens")

feature_lens = []
if audio_lens is not None:
	if isinstance(audio_lens, torch.Tensor):
		audio_lens_list = audio_lens.tolist()
	else:
		audio_lens_list = list(audio_lens) if hasattr(audio_lens, "__iter__") else [audio_lens]

	for length in audio_lens_list:
		if length > 0:
			feature_len = calculate_audio_feature_length(int(length))
			feature_lens.append(feature_len)

# CRITICAL: Align feature_lens with mm_items['audio'] count
if num_audio_items > 0:
	if len(feature_lens) < num_audio_items:
		default_feature_len = 250
		pad_count = num_audio_items - len(feature_lens)
		feature_lens.extend([default_feature_len] * pad_count)
	elif len(feature_lens) > num_audio_items:
		feature_lens = feature_lens[:num_audio_items]
elif not feature_lens:
	feature_lens = [250]
```

音频输入转换为 Mel 频谱之后需要再进行 adapter 处理转换成对应的向量特征方便与文本向量拼接。这里的 padding 逻辑非常诡异，feature_lens 音频条目与原始的音频条目没有一致时，竟然是 padding 条目数，而且数量超过的时候竟然是直接截断多余的条目。注意！这里不是单条 padding 到最大可容许 token 数！

于是我尝试在 A100 上配置启动了 `step aduio 2`，使用如下配置

```yaml
vllm serve stepfun-ai/Step-Audio-2-mini \
--omni --host 127.0.0.1 --port 8092 \
--deploy-config ./deploy-single-gpu.yaml \
--trust-remote-code --enforce-eager
```

输入一个 40s的 音频后报错：

> RuntimeError: The size of tensor a (2001) must match the size of tensor b (1500) at non-singleton dimension 1

具体详细情况查看[issue](https://github.com/vllm-project/vllm-omni/issues/9929)

## 2. 定位根因

经过分析，作者应该是在接入`step audio2`的时候，设定了 25s 音频作为单条输入的上限，在 `audio_len`设置。然而单条 item 的 token 没有根据这个上限计算而是硬编码为了 250，对应 20s 的音频输入。也因为没有对输入进行校验，当前输入一条完整的 40s 音频时，`AudioEncoder` 前向中的 `positional_embedding` 最大只有 1500对应 30s的音频输入，无法满足40s输入，框架报错`RuntimeError`。

## 3. 解决方案

显式地设置各类变量的上限：

- 根据上游的issue中指出的模型单条处理能力的上限在[60s](https://github.com/stepfun-ai/Step-Audio2/issues/65#issuecomment-3349733269), 于是将单条音频的长度上限限制为 60s，并对输入进行强校验，超出这个长度直接抛出异常而不是静默。
- 输入的最高容许的长度超过`position_embedding`支持的大小后，需要对输入进行额外处理，同样遵循上游将一段音频的[切分成25s的chunk](https://github.com/stepfun-ai/Step-Audio2/blob/7c58630/stepaudio2.py#L113-L117)的做法，用词表中支持的`<audio_start> <audio_end>`包裹一个chunk区分边界，token仍然由`<audio_patch>`占位。

选择 25s 作为chunk的大小是因为虽然`positional_embedding`支持 30s, 但是在 wav 到 mel 的转换过程中还有额外的 padding 的，30s的原始音频输入同样也会报错的。考虑到这些情况，25s是一个合适的大小，上游的处理就是如此。

采用 chunk-wise 的输入处理之后，新的问题就产生了，假设一段输入为 25.01 s 的音频，chunk 处理之后极短的尾端 0.01s 在之前的设计中仍然会有一个`<audio patch>`，因为原有的逻辑是:

>     return max(1, adapter_output_len)
>
> 这里的我的决策是，既然极短音频在经过 adpter 之后就是空的特征，对应的`<audio_patch>`也应该为空，允许模型产生空的特征而不是兜底添加一个`<audio_patch>`。这样也统一了空输入的处理，当输入的音频为空输出的特征也为空。

- 因此对应的 `get_mm_max_tokens_per_item()` `get_dummy_mm_data()`都通过统一集中的最长单条音频和单个chunk大小来实现计算。(这里还有一点余留的小的尾巴没有处理，step audio2 中是有一个 constant 的 python 文件来管理这些变量的，而现有设计是在 init函数中设置，是否有更好的设计方式后续有机会再加)

## 4. 系列 PR 的开端

在做这个 bugfix PR的时候，回测阶段用 `LibriSpeech`希望去测试 < 25s 的音频输入的输出行为前后是否出现差异，因为 After 里新增了额外的 token。而对于超过 25s 的音频需要去验证框架是否能正确工作，在用 example/ 下的文件进行离线测试的时候发现 ASR prompt 有问题，导致了模型输出重复直到到达预设的上限。

至此，开始完整的走读代码的全部逻辑实现后续的的 PR。

## reference

> issue: [#9929](https://github.com/vllm-project/vllm-omni/issues/9929)
> pr: [#9927](https://github.com/vllm-project/vllm-omni/pull/9927)
