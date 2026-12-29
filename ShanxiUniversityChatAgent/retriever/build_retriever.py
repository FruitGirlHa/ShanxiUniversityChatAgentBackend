from pathlib import Path
from typing import List
from docling.document_converter import DocumentConverter
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain.schema import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
import pickle


# import os
#
# os.environ["HTTP_PROXY"] = "http://127.0.0.1:7890"
# os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7890"

class DocumentProcessor:
    """
    文档处理器：用 Docling 将 PDF/DOCX/TXT/MD 转为 Markdown，
    然后按标题层级切分成 chunk。
    """

    def __init__(self):
        # 标题层级：一级标题 #，二级标题 ##
        self.headers = [
            ("##", "Header 2")
        ]
        self.converter = DocumentConverter()
        self.splitter = MarkdownHeaderTextSplitter(self.headers)

    def process_folder(self, folder_path: str) -> List[Document]:
        """处理文件夹下所有支持的文档，返回切分后的 Document 列表"""
        all_chunks = []
        folder = Path(folder_path)
        # 支持的格式
        supported_extensions = {'.pdf', '.docx', '.md'}
        for file_path in folder.rglob("*"):
            if file_path.suffix.lower() not in supported_extensions:
                continue
            try:
                chunks = self._process_single_file(file_path)
                all_chunks.extend(chunks)
                print(f"✓ 处理完成: {file_path.name} → {len(chunks)} 个 chunk")
            except Exception as e:
                print(f"✗ 处理失败: {file_path.name}, 原因: {e}")

        print(f"\n总计: {len(all_chunks)} 个 chunk")
        return all_chunks
    # def process_folder(self, folder_path: str) -> List[Document]:
    #     """处理文件夹下所有支持的文档，返回切分后的 Document 列表"""
    #     all_chunks = []
    #     folder = Path(folder_path)
    #     # 支持的格式
    #     supported_extensions = {'.pdf', '.md'}
    #     for file_path in folder.rglob("*"):
    #         if file_path.suffix.lower() not in supported_extensions:
    #             continue
    #
    #         chunks = self._process_single_file(file_path)
    #         all_chunks.extend(chunks)
    #     print(f"\n总计: {len(all_chunks)} 个 chunk")
    #     return all_chunks

    def _process_single_file(self, file_path: Path) -> List[Document]:
        """用 Docling 转换单个文件，然后按标题切分"""
        # Docling 转换：PDF/DOCX → Markdown
        result = self.converter.convert(str(file_path))

        markdown_text = result.document.export_to_markdown()

        output_file = f"{file_path.stem}.txt"
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(markdown_text)

        # 按 Markdown 标题层级切分
        chunks = self.splitter.split_text(markdown_text)

        # 给每个 chunk 加上文件来源元数据
        for chunk in chunks:
            chunk.metadata["source"] = file_path.name
            chunk.metadata["file_path"] = str(file_path)

            headers_parts = []
            for prefix, key in self.headers:
                if key in chunk.metadata:
                    headers_parts.append(f"{chunk.metadata[key]}")
            if headers_parts:
                chunk.page_content = "\n".join(headers_parts) + "\n" + chunk.page_content

        return chunks


class RetrieverBuilder:
    """
    构建混合检索器：BM25 + 向量检索
    """

    def __init__(
            self,
            embedding_model: str = "model/bge-m3",
            vector_store_path: str = "model/vector_store",
            bm25_path: str = "model/bm25_index.pkl",
            vector_weight: float = 0.6,
            bm25_weight: float = 0.4
    ):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}  # 极其重要！归一化向量，保证余弦相似度计算准确
        )
        self.vector_store_path = vector_store_path
        self.bm25_path = bm25_path
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        print("retriever初始化完成")

    def build_vector_store(self, documents: List[Document]) -> Chroma:
        """构建向量数据库"""
        vector_store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.vector_store_path
        )
        print(f"向量库已保存到 {self.vector_store_path}")
        return vector_store

    def build_bm25(self, documents: List[Document]) -> BM25Retriever:
        """构建 BM25 检索器并保存"""
        bm25 = BM25Retriever.from_documents(documents)

        # 保存 BM25 到文件
        with open(self.bm25_path, 'wb') as f:
            pickle.dump(bm25, f)
        print(f"BM25 检索器已保存到 {self.bm25_path}")
        return bm25

    def _assemble_retriever(
            self,
            vector_store: Chroma,
            bm25: BM25Retriever
    ) -> EnsembleRetriever:
        """组装混合检索器（内部方法）"""
        vector_retriever = vector_store.as_retriever(search_kwargs={"k": 5})
        bm25.k = 5

        hybrid_retriever = EnsembleRetriever(
            retrievers=[bm25, vector_retriever],
            weights=[self.bm25_weight, self.vector_weight]
        )
        print("混合检索器构建完成")
        return hybrid_retriever

    def build_from_documents(self, documents: List[Document]) -> EnsembleRetriever:
        """
        从文档构建混合检索器（第一次构建时使用）。
        会覆盖已有的向量库和 BM25。
        """
        vector_store = self.build_vector_store(documents)
        bm25 = self.build_bm25(documents)
        # 组装混合检索器
        return self._assemble_retriever(vector_store, bm25)

    def load_from_disk(self) -> EnsembleRetriever:
        """
        从磁盘加载已有的向量库和 BM25（后续使用时调用）。
        不会重新构建，直接加载。
        """
        # 加载向量库
        vector_store = Chroma(
            persist_directory=self.vector_store_path,
            embedding_function=self.embeddings
        )
        print(f"从 {self.vector_store_path} 加载了向量库")

        results = vector_store.get()
        print("总共有", len(results["documents"]), "个 chunk\n")

        # 加载 BM25
        with open(self.bm25_path, 'rb') as f:
            bm25 = pickle.load(f)
        print(f"从 {self.bm25_path} 加载了 BM25 检索器")

        print("BM25 里有", len(bm25.docs), "个文档\n")

        # 组装混合检索器
        return self._assemble_retriever(vector_store, bm25)


if __name__ == "__main__":
    # 1. 处理文档：PDF/DOCX → Markdown → 切分
    processor = DocumentProcessor()
    documents = processor.process_folder("D:/py/ShanxiUniversityChatAgent/docs")

    # 2. 构建混合检索器：向量库 + BM25
    builder = RetrieverBuilder(
        embedding_model = "../model/bge-m3",
        vector_store_path = "../model/vector_store",
        bm25_path = "../model/bm25_index.pkl",
        )
    hybrid_retriever = builder.build_from_documents(documents=documents)

