#!/usr/bin/env python3
"""
表情包语义搜索 MCP Server
提供工具：
  - search_sticker: 文本语义搜索表情包
  - random_sticker: 随机获取一个表情包
  - send_sticker: 将表情包复制到 Hermes 媒体目录
"""

import os
import sys
import shutil
import random

# 国内镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
from cn_clip.clip import load_from_name as cn_clip_load, tokenize as cn_clip_tokenize
import chromadb
from mcp.server import MCPServer
from pathlib import Path

# ── 配置 ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = PROJECT_ROOT / "index" / "chroma_db"
COLLECTION_NAME = "sticker"
MODEL_NAME = "ViT-B-16"
MODEL_DOWNLOAD_ROOT = str(PROJECT_ROOT / "models")
HERMES_MEDIA_DIR = Path.home() / ".hermes" / "cache" / "images"
SIMILARITY_THRESHOLD = 0.2
DEVICE = "cpu"

# ── 全局缓存（懒加载） ────────────────────────────────
_model = None
_preprocess = None
_tokenizer = None
_client = None
_collection = None


def _load_model():
    """懒加载 Chinese-CLIP 模型"""
    global _model, _preprocess, _tokenizer
    if _model is not None:
        return
    print("[MCP] 正在加载 Chinese-CLIP 模型...", flush=True)
    _model, _preprocess = cn_clip_load(MODEL_NAME, device=DEVICE, download_root=MODEL_DOWNLOAD_ROOT)
    _model.eval()
    print("[MCP] 模型加载完成", flush=True)


def get_collection():
    """获取 ChromaDB collection"""
    global _client, _collection
    if _collection is not None:
        return _collection
    print("[MCP] 正在连接 ChromaDB...", flush=True)
    _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    _collection = _client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    print(f"[MCP] ChromaDB 连接完成，共 {_collection.count()} 条记录", flush=True)
    return _collection


def encode_text(query: str) -> list:
    """文本 → 向量"""
    _load_model()
    tokens = cn_clip_tokenize([query]).to(DEVICE)
    with torch.no_grad():
        features = _model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True)
    return features.cpu().tolist()[0]


# ── MCP Server ────────────────────────────────────────
server = MCPServer(
    name="sticker-search",
    description="表情包语义搜索，根据文字描述搜索最匹配的表情包图片",
)


@server.tool(
    name="search_sticker",
    description="根据文字描述搜索表情包。输入情感或场景关键词（如'开心''无语''猫'），返回最匹配的表情包图片路径。"
)
def search_sticker(query: str, top_k: int = 3) -> str:
    """
    语义搜索表情包
    Args:
        query: 搜索关键词，如"开心""无语""猫咪"
        top_k: 返回结果数量，默认3
    """
    collection = get_collection()

    if collection.count() == 0:
        return "表情包索引为空，请先运行索引脚本 (scripts/index.py)"

    # 文本编码
    query_embedding = encode_text(query)

    # 向量搜索
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    if not results["documents"][0]:
        return f"未找到与 '{query}' 相关的表情包"

    # 组装结果，过滤低相似度
    output_lines = [f"表情包搜索结果（查询: {query}）:\n"]
    valid_count = 0

    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        similarity = 1 - dist
        if similarity < SIMILARITY_THRESHOLD:
            continue
        valid_count += 1
        output_lines.append(
            f"  {valid_count}. 相似度: {similarity:.2%} | 分类: {meta['category']} | 路径: {meta['path']}"
        )

    if valid_count == 0:
        return f"未找到与 '{query}' 足够相关的表情包（相似度均低于 {SIMILARITY_THRESHOLD:.0%}）"

    return "\n".join(output_lines)


@server.tool(
    name="random_sticker",
    description="随机获取一个表情包。可指定分类（如'猫咪''搞笑'），不指定则从全部中随机。"
)
def random_sticker(category: str = "") -> str:
    """
    随机获取一个表情包
    Args:
        category: 可选，指定分类文件夹名
    """
    collection = get_collection()

    if collection.count() == 0:
        return "表情包索引为空，请先运行索引脚本 (scripts/index.py)"

    if category:
        # 按分类过滤
        results = collection.get(
            where={"category": category},
            include=["metadatas"],
        )
        if not results["ids"]:
            return f"分类 '{category}' 下没有表情包"
        idx = random.randint(0, len(results["ids"]) - 1)
        meta = results["metadatas"][idx]
        return f"随机表情包 | 分类: {meta['category']} | 路径: {meta['path']}"
    else:
        # 全库随机
        total = collection.count()
        offset = random.randint(0, total - 1)
        results = collection.get(
            limit=1,
            offset=offset,
            include=["metadatas"],
        )
        if not results["ids"]:
            return "未找到表情包"
        meta = results["metadatas"][0]
        return f"随机表情包 | 分类: {meta['category']} | 路径: {meta['path']}"


@server.tool(
    name="send_sticker",
    description="将表情包图片链接到 Hermes 媒体目录，返回 MEDIA: 路径以便发送。适用于 QQ Bot 等需要从媒体目录发送图片的场景。"
)
def send_sticker(image_path: str) -> str:
    """
    将图片符号链接到 Hermes 媒体目录（不复制，零额外空间占用）
    Args:
        image_path: 图片绝对路径
    """
    src = Path(image_path)
    if not src.exists():
        return f"错误: 图片不存在 - {image_path}"

    # 确保 Hermes 媒体目录存在
    HERMES_MEDIA_DIR.mkdir(parents=True, exist_ok=True)

    # 创建符号链接（如已存在则替换）
    dst = HERMES_MEDIA_DIR / src.name
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(str(src), str(dst))

    return f"MEDIA:{dst}"


# ── 启动 ──────────────────────────────────────────────
if __name__ == "__main__":
    server.run()
