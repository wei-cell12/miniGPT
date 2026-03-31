"""
使用书籍数据训练 GPT 文本生成模型（带 BPE 分词）
支持从 Project Gutenberg 下载书籍
"""

import os
import sys
import torch
import requests
from torch.utils.data import Dataset
from model import GPT
from trainer import Trainer
from utils import set_seed, setup_logging, CfgNode as CN
from bpe import BPETokenizer

# =============================================================================
# 1️⃣ 下载书籍数据
# =============================================================================

class BookDownloader:
    """从 Project Gutenberg 下载书籍"""
    
    # Gutenberg 中的热门书籍 ID
    BOOK_IDS = {
        'shakespeare': 100,           # Shakespeare 全集
        'pride_prejudice': 1342,      # 傲慢与偏见
        'jane_eyre': 1260,            # 简爱
        'great_expectations': 1861,   # 远大前程
        'frankenstein': 84,           # 科学怪人
        'sherlock': 1661,             # 夏洛克·福尔摩斯
        'moby_dick': 2701,            # 白鲸
        'paradise_lost': 20030,       # 失乐园
    }
    
    BASE_URL = "https://www.gutenberg.org/cache/epub"
    
    @staticmethod
    def download_book(book_name: str, save_path: str = './data'):
        """
        下载单本书籍
        
        Args:
            book_name: 书籍名称（来自 BOOK_IDS）
            save_path: 保存路径
        """
        os.makedirs(save_path, exist_ok=True)
        
        if book_name not in BookDownloader.BOOK_IDS:
            print(f"❌ 书籍 '{book_name}' 不在列表中")
            print(f"可用书籍: {list(BookDownloader.BOOK_IDS.keys())}")
            return None
        
        book_id = BookDownloader.BOOK_IDS[book_name]
        url = f"{BookDownloader.BASE_URL}/{book_id}/cache/epub.txt"
        file_path = os.path.join(save_path, f"{book_name}.txt")
        
        if os.path.exists(file_path):
            print(f"✅ 文件已存在: {file_path}")
            return file_path
        
        print(f"📥 下载 {book_name} (ID: {book_id})...")
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            # 清理文本（移除 Gutenberg 头尾信息）
            text = response.text
            start_idx = text.find('***')
            if start_idx != -1:
                # 找到第二个 *** 标记
                start_idx = text.find('***', start_idx + 3)
                text = text[start_idx + 3:]
            
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(text)
            
            print(f"✅ 下载完成! 文件大小: {len(text)/1024/1024:.2f}MB")
            return file_path
            
        except Exception as e:
            print(f"❌ 下载失败: {e}")
            return None
    
    @staticmethod
    def download_multiple_books(book_names: list, save_path: str = './data'):
        """下载多本书籍并合并"""
        os.makedirs(save_path, exist_ok=True)
        
        all_texts = []
        for book_name in book_names:
            file_path = BookDownloader.download_book(book_name, save_path)
            if file_path:
                with open(file_path, 'r', encoding='utf-8') as f:
                    all_texts.append(f.read())
        
        combined_path = os.path.join(save_path, 'combined_books.txt')
        with open(combined_path, 'w', encoding='utf-8') as f:
            f.write('\n\n'.join(all_texts))
        
        print(f"✅ 合并完成! 总文件大小: {os.path.getsize(combined_path)/1024/1024:.2f}MB")
        return combined_path

# =============================================================================
# 2️⃣ 数据集类（使用 BPE 分词）
# =============================================================================

class BPEBookDataset(Dataset):
    """使用 BPE 分词的书籍数据集"""
    
    @staticmethod
    def get_default_config():
        C = CN()
        C.block_size = 256  # 上下文长度（token 数）
        C.train_split = 0.9  # 训练/测试 比例
        return C
    
    def __init__(self, config, data_path: str, split: str = 'train'):
        self.config = config
        self.split = split
        
        # 初始化 BPE 分词器（会自动下载 GPT-2 的 encoder.json 和 vocab.bpe）
        print("🔄 初始化 BPE 分词器...")
        self.tokenizer = BPETokenizer()
        self.vocab_size = 50257  # GPT-2 的词表大小
        
        # 读取原始文本
        print(f"📖 读取数据: {data_path}")
        with open(data_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        print(f"📊 原始文本大小: {len(text)/1024/1024:.2f}MB ({len(text):,} 字符)")
        
        # 使用 BPE 编码整个文本
        print("🔢 使用 BPE 分词...")
        self.tokens = self.tokenizer.encoder.encode(text)  # 返回整数列表
        
        print(f"📊 编码后 Token 数: {len(self.tokens):,}")
        print(f"   压缩比: {len(text)/len(self.tokens):.2f}x (字符 -> token)")
        
        # 划分训练集/测试集
        split_idx = int(len(self.tokens) * config.train_split)
        if split == 'train':
            self.tokens = self.tokens[:split_idx]
        else:
            self.tokens = self.tokens[split_idx:]
        
        print(f"✅ {split.upper()} 集 Token 数: {len(self.tokens):,}")
    
    def get_vocab_size(self):
        return self.vocab_size
    
    def get_block_size(self):
        return self.config.block_size
    
    def __len__(self):
        return len(self.tokens) - self.config.block_size
    
    def __getitem__(self, idx):
        # 取出一个 block 的 token
        chunk = self.tokens[idx:idx + self.config.block_size + 1]
        # 返回 (输入, 目标)
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y

# =============================================================================
# 3️⃣ 训练配置
# =============================================================================

def get_config():
    C = CN()
    
    # 系统配置
    C.system = CN()
    C.system.seed = 3407
    C.system.work_dir = './out/book_gpt_bpe'
    
    # 数据配置
    C.data = BPEBookDataset.get_default_config()
    
    # 模型配置
    C.model = GPT.get_default_config()
    C.model.model_type = 'gpt-mini'  # 可选: gpt-nano, gpt-mini, gpt, gpt2
    
    # 训练配置
    C.trainer = Trainer.get_default_config()
    C.trainer.learning_rate = 5e-4
    C.trainer.max_iters = 10000  # 训练迭代次数
    C.trainer.batch_size = 64
    C.trainer.num_workers = 4
    
    return C

# =============================================================================
# 4️⃣ 主训练程序
# =============================================================================

if __name__ == '__main__':
    print("=" * 70)
    print("🚀 GPT 书籍文本生成模型训练器（使用 BPE 分词）")
    print("=" * 70)
    
    # 第一步：下载书籍
    print("\n📚 第一步：下载书籍数据")
    print("-" * 70)
    
    # 下载单本或多本书籍
    books_to_download = ['shakespeare', 'pride_prejudice', 'jane_eyre']
    data_path = BookDownloader.download_multiple_books(books_to_download)
    
    # 或者自己上传一个 input.txt 文件
    # data_path = 'input.txt'
    
    # 第二步：配置和初始化
    print("\n⚙️  第二步：初始化配置")
    print("-" * 70)
    
    config = get_config()
    config.merge_from_args(sys.argv[1:])
    print(config)
    setup_logging(config)
    set_seed(config.system.seed)
    
    # 第三步：构建数据集和模型
    print("\n📖 第三步：构建数据集和模型")
    print("-" * 70)
    
    train_dataset = BPEBookDataset(config.data, data_path, split='train')
    test_dataset = BPEBookDataset(config.data, data_path, split='test')
    
    # 配置模型
    config.model.vocab_size = train_dataset.get_vocab_size()
    config.model.block_size = train_dataset.get_block_size()
    model = GPT(config.model)
    
    print(f"✅ 模型参数数量: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    
    # 第四步：训练
    print("\n🏋️  第四步：开始训练")
    print("-" * 70)
    
    trainer = Trainer(config.trainer, model, train_dataset)
    
    # 定义回调函数
    def batch_end_callback(trainer):
        # 每 10 步打印一次损失
        if trainer.iter_num % 10 == 0:
            print(f"iter {trainer.iter_num:5d}: train loss {trainer.loss.item():.5f}")
        
        # 每 500 步采样生成一次文本
        if trainer.iter_num % 500 == 0:
            model.eval()
            with torch.no_grad():
                # 从简单的提示开始生成
                prompt = "The"
                # 使用 BPE 编码提示
                x = train_dataset.tokenizer(prompt)
                x = x.to(trainer.device)
                
                # 生成 200 个 token
                y = model.generate(
                    x,
                    max_new_tokens=200,
                    temperature=0.8,
                    do_sample=True,
                    top_k=50
                )[0]
                
                # 使用 BPE 解码
                completion = train_dataset.tokenizer.decode(y.cpu())
                print("\n" + "="*70)
                print("📝 生成样本:")
                print("="*70)
                print(completion)
                print("="*70 + "\n")
            
            # 保存模型
            os.makedirs(config.system.work_dir, exist_ok=True)
            ckpt_path = os.path.join(config.system.work_dir, "model.pt")
            torch.save(model.state_dict(), ckpt_path)
            print(f"💾 模型已保存: {ckpt_path}\n")
            
            model.train()
    
    trainer.set_callback('on_batch_end', batch_end_callback)
    
    # 运行训练
    trainer.run()
    
    print("\n✅ 训练完成!")