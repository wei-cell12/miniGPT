"""
使用训练好的 GPT 模型生成文本
"""

import torch
from model import GPT
from bpe import BPETokenizer
from utils import CfgNode as CN

def load_model(checkpoint_path='./out/book_gpt_bpe/model.pt'):
    """加载训练好的模型"""

    # 1. 配置模型（必须和训练时一致）
    config = CN()
    config.model_type = 'gpt-mini'  # 改成你训练时用的模型
    config.vocab_size = 50257
    config.block_size = 256
    config.n_layer = 6
    config.n_head = 6
    config.n_embd = 192
    config.embd_pdrop = 0.1
    config.resid_pdrop = 0.1
    config.attn_pdrop = 0.1
    config.resid_dropout = 0.1
    config.attn_dropout = 0.1

    # 2. 创建模型
    model = GPT(config)

    # 3. 加载权重
    print(f"📥 加载模型: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(state_dict)

    # 4. 设置为评估模式
    model.eval()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    print(f"✅ 模型已加载到 {device}")

    return model, device

def generate_text(model, device, prompt="The", max_tokens=200, temperature=0.8, top_k=50):
    """生成文本"""

    # 1. 初始化分词器
    tokenizer = BPETokenizer()

    # 2. 编码提示词
    context = tokenizer(prompt).to(device)

    print(f"\n📝 提示词: '{prompt}'")
    print(f"🎲 参数: max_tokens={max_tokens}, temperature={temperature}, top_k={top_k}")
    print("=" * 70)

    # 3. 生成
    with torch.no_grad():
        output = model.generate(
            context,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=True,
            top_k=top_k
        )

    # 4. 解码
    generated_text = tokenizer.decode(output[0])

    print(generated_text)
    print("=" * 70)

    return generated_text

if __name__ == '__main__':
    # 加载模型
    model, device = load_model('./out/book_gpt_bpe/model.pt')

    # 生成文本示例
    generate_text(model, device, prompt="The king", max_tokens=200)

    # 交互式生成
    print("\n💬 交互模式（输入 'quit' 退出）")
    while True:
        prompt = input("\n请输入提示词: ")
        if prompt.lower() == 'quit':
            break
        generate_text(model, device, prompt=prompt, max_tokens=150)
