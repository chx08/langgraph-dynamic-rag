# 导入所需的基础Python库
import os
import sys
from turtle import st
import chromadb
from dotenv import load_dotenv  # 用于加载.env环境变量文件
from typing import List, Optional, Dict, Any  # 类型提示
from sqlalchemy.orm import query
from typing_extensions import TypedDict  # 用于定义结构化数据类型
from pathlib import Path  # 用于处理文件路径
import logging

from prompt import CHOICE_CATEGORY_PROMPT, RAG_PROMPT  

# 加载环境变量（从.env文件读取API密钥等配置）
load_dotenv()

# 配置日志系统，用于跟踪程序运行过程
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 环境变量设置
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")  # 获取阿里云通义千问API密钥
os.environ["DASHSCOPE_API_KEY"] = DASHSCOPE_API_KEY
os.environ["LANGSMITH_TRACING"] = "true"  # 启用LangSmith调试跟踪
os.environ["LANGSMITH_PROJECT"] = "langchain-study-rag"  # 项目名称
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY", "")
os.environ["LANGSMITH_ENDPOINT"] = os.getenv("LANGSMITH_ENDPOINT", "")

# LangChain核心组件导入
from langchain_community.llms import Tongyi  # 阿里云通义千问大语言模型
from langchain_community.embeddings import HuggingFaceEmbeddings  # 文本嵌入模型
from langchain_community.vectorstores import Chroma  # 向量数据库
from langchain_community.document_loaders import (  # 文档加载器
    PyPDFLoader, TextLoader  # PDF和文本文件加载器
)
from langchain_text_splitters import RecursiveCharacterTextSplitter  # 文本分割器
from langchain_core.documents import Document  # 文档对象
from langchain_core.prompts import ChatPromptTemplate  # 提示词模板
from langchain_core.output_parsers import StrOutputParser  # 字符串输出解析器

# LangGraph核心组件导入 - 用于构建有状态的工作流图
from langgraph.graph import StateGraph, START, END


# ===== LangGraph状态管理 =====
# 在LangGraph中，State是在整个工作流中传递的数据结构
# 每个节点都可以读取和修改这个状态

class RAGState(TypedDict):
    """RAG工作流的状态定义 - 包含查询处理过程中的所有数据"""
    query: str                    # 用户输入的问题
    category: str | None          # LLM选择的知识库类别
    documents: List[Document]     # 原始文档列表
    retrieved_docs: List[Document] # 检索到的相关文档
    context: str                  # 从检索文档中提取的上下文
    response: str                 # AI生成的最终回答
    error: Optional[str]          # 错误信息（如果有的话）
    metadata: Dict[str, Any]      # 元数据（如检索文档数量、响应长度等）


class DocumentIngestionState(TypedDict):
    """文档摄取工作流的状态定义 - 跟踪文档处理过程"""
    file_paths: List[str]         # 要处理的文件路径列表
    will_add_category: str | None # 将要添加的类别
    documents: List[Document]     # 加载后的文档对象
    chunks: List[Document]        # 分割后的文档块
    vector_store_ready: bool      # 向量数据库是否准备就绪
    error: Optional[str]          # 错误信息

    query: Optional[str]          # 用户在摄取时的提问
    immediate_response: Optional[str] # 针对当前文档的回答


class RAGWorkflow:
    """完整的RAG工作流实现类 - 使用LangGraph构建"""
    
    def __init__(self):
        """初始化RAG系统的所有组件"""
        
        # 初始化大语言模型 - 用于生成最终答案
        self.llm = Tongyi(
            model="qwen-max",        # 使用通义千问最大模型
            streaming=False,         # 关闭流式输出，RAG需要完整响应
            temperature=0.7,         # 控制回答的创造性（0-1，越高越创造性）
            top_p=0.8,              # 控制词汇选择的多样性
            api_key=DASHSCOPE_API_KEY
        )
        
        # 初始化嵌入模型 - 用于将文本转换为向量进行相似度搜索
        self.embeddings = HuggingFaceEmbeddings(
            # 使用轻量级的句子嵌入模型，适合中英文
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'mps'},  # 使用Apple Silicon的GPU加速
            encode_kwargs={'normalize_embeddings': True}  # 标准化嵌入向量
        )
        
        # 初始化文本分割器 - 将长文档分割成小块便于检索
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,         # 每个文档块的最大字符数
            chunk_overlap=200,       # 块之间的重叠字符数（保持上下文连续性）
            length_function=len,     # 使用字符长度计算
            separators=["\n\n", "\n", " ", ""]  # 按段落、行、空格的优先级分割
        )
        
        # 向量数据库配置
        self.vector_store = None            # 向量存储（初始化后设置）
        self.vector_store_path = "./chroma_db"  # 数据库保存路径

        # 这参数好像没意义
        # self.read_history_knowledge = False      # 是否使用历史知识库，默认禁用，初始化后可更改
        
        self.collectionNames = self._get_category_from_db()     # 分类向量数据
        # self.will_add_category = None                         # 将要添加的类别
        
        # 创建LangGraph工作流 - 这里是核心！
        self.ingestion_workflow = self._create_ingestion_workflow()  # 文档摄取流程
        self.rag_workflow = self._create_rag_workflow()             # RAG查询流程
        
        # RAG提示词模板 - 定义AI如何使用检索到的信息回答问题
        self.rag_prompt = ChatPromptTemplate.from_template(RAG_PROMPT)

        self.choice_category_promt = ChatPromptTemplate.from_template(CHOICE_CATEGORY_PROMPT)

    def _get_category_from_db(self) -> List[str]:
        # 
        client = chromadb.PersistentClient(self.vector_store_path)
        collections = client.list_collections()
        return [col.name for col in collections]
    
    def _create_ingestion_workflow(self) -> StateGraph:
        """创建文档摄取工作流 - LangGraph的核心概念！"""
        # 创建状态图，指定使用DocumentIngestionState作为状态类型
        workflow = StateGraph(DocumentIngestionState)
        
        # 添加处理节点 - 每个节点是一个处理步骤
        workflow.add_node("load_documents", self._load_documents)        # 加载文档入库
        # workflow.add_node("find_category", self._find_category)            # 确认查询类别
        workflow.add_node("chunk_documents", self._chunk_documents)      # 分割文档
        workflow.add_node("create_vector_store", self._create_vector_store)  # 创建向量库
        workflow.add_node("handle_ingestion_error", self._handle_ingestion_error)  # 错误处理

        workflow.add_node("answer_from_current_docs", self._answer_from_current_docs)  # 即时回答
        
        # 定义工作流的边（流程路径）
        workflow.add_edge(START, "load_documents")  # 工作流从加载文档开始
        
        # 添加条件边 - 根据处理结果决定下一步
        workflow.add_conditional_edges(
            "load_documents",           # 从这个节点
            self._check_documents_loaded,  # 使用这个函数检查状态
            {
                "success": "chunk_documents",      # 成功则分割文档
                "error": "handle_ingestion_error"  # 失败则处理错误
            }
        )
        workflow.add_conditional_edges(
            "chunk_documents",
            self._check_chunks_created,
            {
                "success": "create_vector_store",   # 成功则创建向量库
                "error": "handle_ingestion_error"   # 失败则处理错误
            }
        )

        workflow.add_conditional_edges(
            "create_vector_store",
            self._should_answer_question,
            {
                "answer": "answer_from_current_docs",   # 回答则即时回答
                "end": END                              # 没有问题则结束
            }
        )
        
        # 无条件边 - 直接连接到END
        workflow.add_edge("create_vector_store", END)      # 创建向量库后结束
        workflow.add_edge("handle_ingestion_error", END)   # 错误处理后也结束
        
        # 编译工作流图，返回可执行的工作流
        return workflow.compile()

    def add_new_category(self, category_name: str) -> bool:
        """
        显式创建一个新的知识库类别 (Collection)
        返回: True 创建成功, False 失败
        """
        try:
            logger.info(f"正在尝试创建新类别: {category_name}")
            
            # 1. 连接数据库
            client = chromadb.PersistentClient(path=self.vector_store_path)
            
            # 2. 核心方法：get_or_create_collection
            # 如果不存在则创建，如果已存在则获取（不会报错，比较安全）
            # 你也可以用 create_collection，但如果重名会报错，get_or_create 更稳健
            client.get_or_create_collection(name=category_name)
            
            # 3. 只有当上面步骤没报错，才更新内存缓存
            if category_name not in self.collectionNames:
                self.collectionNames.append(category_name)
                logger.info(f"类别 '{category_name}' 已添加至缓存列表")
            
            return True
            
        except Exception as e:
            logger.error(f"创建类别失败: {str(e)}")
            return False

    def _answer_from_current_docs(self, state: DocumentIngestionState) -> DocumentIngestionState:
        """
        只基于当前正在摄取的文档回答问题
        策略：使用内存级 Chroma 做临时索引，确保不混入历史数据
        """
        try:
            query_text = state.get("query")
            chunks = state.get("chunks")
            
            if not query_text or not chunks:
                return state

            logger.info("⚡️ 正在构建临时内存索引，仅用于回答当前文档...")

            # 1. 创建一个临时的、内存级的向量库 (不指定 persist_directory)
            # 这保证了搜索范围 100% 仅限于当前 chunks
            temp_vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                # collection_name="temp_immediate_qa" # 可选，用完即焚
            )

            # 2. 在这个小范围内检索
            retrieved_docs = temp_vector_store.similarity_search(query_text, k=5)
            
            # 3. 构建上下文
            context = "\n\n".join([doc.page_content for doc in retrieved_docs])
            
            # 4. 生成回答
            prompt = self.rag_prompt.format(
                context=context,
                question=query_text
            )
            response = self.llm.invoke(prompt)
            
            logger.info("✅ 即时问答完成")

            # 5. 清理（Python 会自动回收 temp_vector_store，但显式 delete collection 更保险）
            try:
                temp_vector_store.delete_collection()
            except:
                pass

            return {**state, "immediate_response": response}

        except Exception as e:
            logger.error(f"即时回答生成失败: {str(e)}")
            # 即使回答失败，也不要影响 save 的结果，只记录错误
            return {**state, "error": f"入库成功但回答失败: {str(e)}"}
    
    def _create_rag_workflow(self) -> StateGraph:
        """创建RAG查询工作流 - 处理用户问题的核心流程"""
        workflow = StateGraph(RAGState)
        
        # 添加RAG处理节点
        workflow.add_node("validate_query", self._validate_query)          # 验证查询
        workflow.add_node("find_category", self._find_category)            # 确认查询类别
        workflow.add_node("retrieve_documents", self._retrieve_documents)  # 检索相关文档
        workflow.add_node("generate_response", self._generate_response)    # 生成回答
        workflow.add_node("handle_rag_error", self._handle_rag_error)      # 错误处理
        
        # 定义RAG流程路径
        workflow.add_edge(START, "validate_query")  # 从验证查询开始
        
        # 查询验证后的条件分支
        workflow.add_conditional_edges(
            "validate_query",
            self._check_query_valid,
            {
                "valid": "find_category",    # 查询有效则确认查询类别
                "invalid": "handle_rag_error"     # 无效则处理错误
            }
        )

        workflow.add_conditional_edges(
            "find_category",
            self._check_category_found,
            {
                "success": "retrieve_documents",   # 类别找到则检索文档
                "error": "handle_rag_error"       # 失败则处理错误
            }
        )
        
        # 文档检索后的条件分支
        workflow.add_conditional_edges(
            "retrieve_documents",
            self._check_retrieval_success,
            {
                "success": "generate_response",   # 检索成功则生成回答
                "error": "handle_rag_error"       # 失败则处理错误
            }
        )
        
        workflow.add_edge("generate_response", END)    # 生成回答后结束
        workflow.add_edge("handle_rag_error", END)     # 错误处理后结束
        
        return workflow.compile()
    
    # ===== 文档摄取节点 - LangGraph节点函数的实现 =====
    # 这些函数是工作流中的实际处理步骤，每个函数都接收状态并返回更新后的状态
    
    def _load_documents(self, state: DocumentIngestionState) -> DocumentIngestionState:
        """加载文档节点 - 从文件路径读取文档内容"""
        try:
            documents = []
            # 遍历所有要处理的文件路径
            for file_path in state["file_paths"]:
                path = Path(file_path)
                if not path.exists():
                    logger.warning(f"文件不存在: {file_path}")
                    continue
                
                # 根据文件扩展名选择相应的加载器
                if path.suffix.lower() == '.pdf':
                    loader = PyPDFLoader(file_path)      # PDF文件加载器
                elif path.suffix.lower() == '.txt':
                    loader = TextLoader(file_path, encoding='utf-8')  # 文本文件加载器
                else:
                    logger.warning(f"不支持的文件类型: {path.suffix}")
                    continue
                
                # 加载文档并添加到列表
                docs = loader.load()
                documents.extend(docs)
            
            logger.info(f"成功加载 {len(documents)} 个文档")
            # 返回更新后的状态：保持原状态，更新documents字段，清除错误
            return {**state, "documents": documents, "error": None}
            
        except Exception as e:
            logger.error(f"加载文档时出错: {str(e)}")
            # 返回包含错误信息的状态
            return {**state, "error": f"文档加载失败: {str(e)}"}
    
    def _chunk_documents(self, state: DocumentIngestionState) -> DocumentIngestionState:
        """文档分割节点 - 将长文档分割成小块以便检索"""
        try:
            if not state["documents"]:
                return {**state, "error": "没有文档可供分割"}
            
            # 使用文本分割器将文档分割成小块
            chunks = self.text_splitter.split_documents(state["documents"])
            logger.info(f"成功创建 {len(chunks)} 个文档块")
            # 返回更新后的状态
            return {**state, "chunks": chunks, "error": None}
            
        except Exception as e:
            logger.error(f"分割文档时出错: {str(e)}")
            return {**state, "error": f"文档分割失败: {str(e)}"}
    
    def _create_vector_store(self, state: DocumentIngestionState) -> DocumentIngestionState:
        """创建向量数据库节点 - 将文档块转换为向量并存储"""
        try:
            if not state["chunks"]:
                return {**state, "error": "没有文档块可供向量化"}

            # 获取用户在 main 函数中输入的类别
            target_category = state.get("will_add_category")
            
            if not target_category:
                return {**state, "error": "没有提供类别"}

            logger.info(f"正在将数据写入知识库类别: [{target_category}]")

            # 使用Chroma创建向量数据库
            self.vector_store = Chroma.from_documents(
                documents=state["chunks"],          # 文档块
                embedding=self.embeddings,          # 嵌入模型
                persist_directory=self.vector_store_path,  # 持久化路径
                collection_name=target_category            # 集合名称
            )
            
            logger.info(f"向量数据库创建成功，包含 {len(state['chunks'])} 个文档块")
            return {**state, "vector_store_ready": True, "error": None}
            
        except Exception as e:
            logger.error(f"创建向量数据库时出错: {str(e)}")
            return {**state, "error": f"向量数据库创建失败: {str(e)}"}
    
    # ===== RAG查询节点 - 处理用户问题的核心步骤 =====
    
    def _validate_query(self, state: RAGState) -> RAGState:
        """查询验证节点 - 检查用户输入的问题是否有效"""
        try:
            query = state["query"].strip()  # 去除首尾空格
            if not query:
                return {**state, "error": "查询为空"}
            
            if len(query) < 3:  # 问题太短可能无法有效检索
                return {**state, "error": "查询太短"}
            
            # 验证通过，返回清理后的查询
            return {**state, "query": query, "error": None}
            
        except Exception as e:
            return {**state, "error": f"查询验证失败: {str(e)}"}

    def _find_category(self, state: RAGState) -> RAGState:
        """确认类别 - 根据问题判断该使用哪类向量数据库 """
        try:
            available_collections = self._get_category_from_db()
            if not available_collections:
                return {**state, "error": "知识库为空，无法进行分类路由"}

            promt = self.choice_category_promt.format(
                context="，".join(available_collections),   # 向量数据库的数据类别，把列表变成字符串："hr，tech"
                query=state["query"]                    # 用户问题
            )

            chain = self.llm | StrOutputParser()
            category_result = chain.invoke(promt)

            category = category_result.strip().replace("'", "").replace('"', "").replace("。", "")

            logger.info(f"LLM 路由决定: {category}")

            if category not in available_collections:
                # 策略：如果匹配失败，可以回退到 'general' 或者报错
                logger.warning(f"LLM 返回了不存在的分类: {category}，回退到默认或报错")
                # 这里你可以选择返回 error，或者让 category 为 None，后续节点处理
                return {**state, "error": f"无法匹配到有效知识库: {category}"}
            
            return {**state, "category": category}
        
        except Exception as e:
            return {**state, "error": f"确认类别失败: {str(e)}"}

    def _retrieve_documents(self, state: RAGState) -> RAGState:
        """文档检索节点 - 从向量数据库中找到与问题相关的文档"""
        try:
            # 检查向量数据库是否存在
            # if not self.vector_store:
            #     # 尝试从磁盘加载已有的向量数据库
            #     if Path(self.vector_store_path).exists():
            #         self.vector_store = Chroma(
            #             persist_directory=self.vector_store_path,
            #             embedding_function=self.embeddings
            #         )
            #     else:
            #         return {**state, "error": "向量数据库不可用，请先摄取文档。"}

            target_category = state.get("category")
            if not target_category:
                return {**state, "error": "检索阶段丢失了类别信息，请先确认类别"}

            logger.info(f"🔍 正在从知识库 [{target_category}] 中检索...")

            current_vector_store = Chroma(
                persist_directory=self.vector_store_path,
                embedding_function=self.embeddings,
                collection_name=target_category  # <--- 关键：指定查哪个库
            )

            # 执行相似度搜索 - 这是RAG的核心！
            retrieved_docs = current_vector_store.similarity_search(
                state["query"],     # 用户的问题
                k=5                 # 检索最相关的5个文档块
            )
            
            if not retrieved_docs:
                return {**state, "error": f"在分类 '{target_category}' 中没有找到相关文档"}
            
            # 将检索到的文档块合并成上下文字符串
            context = "\n\n".join([doc.page_content for doc in retrieved_docs])
            
            logger.info(f"成功检索到 {len(retrieved_docs)} 个相关文档")
            return {
                **state,
                "retrieved_docs": retrieved_docs,  # 存储检索到的文档
                "context": context,                # 存储合并后的上下文
                "error": None
            }
            
        except Exception as e:
            logger.error(f"检索文档时出错: {str(e)}")
            return {**state, "error": f"文档检索失败: {str(e)}"}
    
    def _generate_response(self, state: RAGState) -> RAGState:
        """回答生成节点 - 使用LLM基于检索到的上下文生成答案"""
        try:
            # 使用模板格式化提示词，包含上下文和用户问题
            prompt = self.rag_prompt.format(
                context=state["context"],    # 检索到的相关信息
                question=state["query"]      # 用户的问题
            )
            
            # 调用大语言模型生成回答
            response = self.llm.invoke(prompt)
            
            # 收集元数据用于分析和调试
            metadata = {
                "num_retrieved_docs": len(state["retrieved_docs"]),  # 检索文档数量
                "context_length": len(state["context"]),            # 上下文长度
                "response_length": len(response)                     # 回答长度
            }
            
            return {
                **state,
                "response": response,      # AI生成的最终回答
                "metadata": metadata,      # 元数据
                "error": None
            }
            
        except Exception as e:
            logger.error(f"生成回答时出错: {str(e)}")
            return {**state, "error": f"回答生成失败: {str(e)}"}
    
    # ===== 条件检查函数 - 决定工作流下一步走向 =====
    # 这些函数被conditional_edges使用，根据当前状态决定下一个节点
    
    def _check_documents_loaded(self, state: DocumentIngestionState) -> str:
        """检查文档是否成功加载"""
        return "error" if state.get("error") else "success"
    
    def _check_chunks_created(self, state: DocumentIngestionState) -> str:
        """检查文档块是否成功创建"""
        return "error" if state.get("error") else "success"

    def _should_answer_question(self, state: DocumentIngestionState) -> str:
        # 检查是否有问题，且没有发生之前的错误
        if state.get("query") and not state.get("error"):
            return "answer"
        return "end"
    
    def _check_query_valid(self, state: RAGState) -> str:
        """检查查询是否有效"""
        return "invalid" if state.get("error") else "valid"
    
    def _check_retrieval_success(self, state: RAGState) -> str:
        """检查文档检索是否成功"""
        return "error" if state.get("error") else "success"

    def _check_category_found(self, state: RAGState) -> str:
        """检查类别是否找到"""
        return "error" if state.get("error") else "success"

    
    
    # ===== 错误处理节点 - 优雅处理各种错误情况 =====
    
    def _handle_ingestion_error(self, state: DocumentIngestionState) -> DocumentIngestionState:
        """处理文档摄取工作流中的错误"""
        logger.error(f"文档摄取工作流错误: {state.get('error', '未知错误')}")
        return state  # 返回当前状态，保留错误信息
    
    def _handle_rag_error(self, state: RAGState) -> RAGState:
        """处理RAG查询工作流中的错误"""
        logger.error(f"RAG工作流错误: {state.get('error', '未知错误')}")
        return state  # 返回当前状态，保留错误信息
    
    # ===== 公共接口方法 - 外部调用的主要入口 =====
    
    def ingest_documents(self, file_paths: List[str], query: str = None, category: str = None) -> bool:
        """摄取文档到RAG系统中 - 这是外部调用文档处理的主要接口"""
        try:
            # 创建初始状态 - 包含要处理的文件路径
            initial_state = DocumentIngestionState(
                file_paths=file_paths,      # 输入：文件路径列表
                will_add_category=category, # 输入：将要添加的类别
                query=query,              # <--- 传入用户问题
                immediate_response=None,  # <--- 初始化回答
                documents=[],               # 将被填充：加载的文档
                chunks=[],                  # 将被填充：文档块
                vector_store_ready=False,   # 将被设置：向量库状态
                error=None                  # 错误信息
            )
            
            # ⭐️ 核心：执行整个文档摄取工作流！
            # 这会按照定义的流程自动执行所有步骤
            result = self.ingestion_workflow.invoke(initial_state)

            return {
                "success": result.get("vector_store_ready", False),
                "response": result.get("immediate_response"), # <--- 返回即时回答
                "error": result.get("error")
            }
            
        except Exception as e:
            logger.error(f"文档摄取出错: {str(e)}")
            return {"success": False, "error": str(e)}
            
            # 检查是否有错误发生
            # if result.get("error"):
            #     logger.error(f"文档摄取失败: {result['error']}")
            #     return False
            
            # 返回向量库是否准备就绪
        #     return result.get("vector_store_ready", False)
            
        # except Exception as e:
        #     logger.error(f"文档摄取过程中出错: {str(e)}")
        #     return False
    
    def query(self, question: str) -> Dict[str, Any]:
        """查询RAG系统 - 这是外部提问的主要接口"""
        try:
            # 创建初始状态 - 包含用户的问题
            initial_state = RAGState(
                query=question,        # 输入：用户问题
                documents=[],          # 暂时为空
                retrieved_docs=[],     # 将被填充：检索到的文档
                context="",            # 将被填充：上下文
                response="",           # 将被填充：AI回答
                error=None,            # 错误信息
                metadata={}            # 将被填充：元数据
            )
            
            # ⭐️ 核心：执行整个RAG查询工作流！
            # 这会自动完成：验证问题 → 检索文档 → 生成回答
            result = self.rag_workflow.invoke(initial_state)
            
            # 返回结构化的结果
            return {
                "success": not bool(result.get("error")),    # 是否成功
                "response": result.get("response", ""),      # AI的回答
                "error": result.get("error"),                # 错误信息
                "metadata": result.get("metadata", {})       # 元数据
            }
            
        except Exception as e:
            logger.error(f"RAG查询过程中出错: {str(e)}")
            return {
                "success": False,
                "response": "",
                "error": f"查询处理失败: {str(e)}",
                "metadata": {}
            }


def main():
    """主函数 - 演示RAG工作流的命令行界面"""
    print("🚀 LangGraph RAG系统已初始化")
    print("=" * 50)
    
    # 初始化RAG工作流系统
    rag_system = RAGWorkflow()
    
    # 主循环 - 提供用户交互界面
    while True:
        try:
            print("\n选项:")
            print("1. 摄取文档 (i)")
            print("2. 提问 (q)")
            print("3. 退出 (exit/quit)")
            # print("4. 使用历史文档（默认禁用）（200/ava）")
            
            choice = input("\n请选择: ").strip().lower()
            
            # 退出程序
            if choice in ["exit", "quit"]:
                print("再见! 👋")
                break

            # 禁用历史信息
            # elif choice in ["200", "ava", "available"]:
            #     print("\n使用历史文档知识")
            #     rag_system.read_history_knowledge = True
            
            # 文档摄取模式
            elif choice in ["i", "1", "ingest"]:
                print("\n文档摄取模式")

                # rag_system.will_add_category = input("请输入将要添加的类别: ").strip()
                category_input = input("请输入将要添加的类别: ").strip()
                if not category_input:
                    print("❌ 没有提供类别")
                    continue

                if category_input not in rag_system.collectionNames:
                    print(f"类别 '{category_input}' 不存在, 是否确认新增类别? (y/n)")
                    confirm = input().strip().lower()
                    if confirm == "y":
                        # 调用专门的创建方法
                        success = rag_system.add_new_category(category_input)
                        if success:
                            print(f"✅ 新类别 '{category_input}' 创建成功！")
                        else:
                            print(f"❌ 创建失败，请检查日志。")
                            continue # 创建失败就不要继续录入文件了
                    else:
                        print("❌ 取消新增类别")
                        return

                file_paths_input = input("请输入文件路径 (用逗号分隔): ").strip()
                
                if not file_paths_input:
                    print("❌ 没有提供文件路径")
                    continue
                
                # 解析文件路径
                file_paths = [path.strip() for path in file_paths_input.split(",")]
                print(f"\n📄 正在摄取 {len(file_paths)} 个文件...")
                
                # 执行文档入库
                # success = rag_system.ingest_documents(file_paths)
                
                # if success:
                #     print("✅ 文档摄取成功!")
                # else:
                #     print("❌ 文档摄取失败。请查看日志了解详情。")

                # 2. 询问是否针对该文档提问
                print("\n(可选) 是否基于当前上传的文档进行提问？(直接回车跳过)")
                user_q = input("问题: ").strip()
                
                # 3. 调用
                # 如果用户没输问题，user_q 就是空字符串，工作流会自动跳过回答步骤
                result = rag_system.ingest_documents(file_paths, query=user_q, category=rag_system.will_add_category)
                
                if result["success"]:
                    print("✅ 文档入库成功!")
                    if result["response"]:
                        print(f"\n💡 基于当前文档的回答:\n{result['response']}")
            
            # RAG查询模式
            elif choice in ["q", "2", "question"]:
                print("\nRAG查询模式")
                question = input("您的问题: ").strip()
                
                if not question:
                    print("❌ 没有提供问题")
                    continue
                
                print("\n🤔 正在处理您的问题...")
                # 执行RAG查询
                result = rag_system.query(question)
                
                if result["success"]:
                    print(f"\n💡 答案:")
                    print("-" * 40)
                    print(result["response"])
                    print("-" * 40)
                    
                    # 显示元数据信息
                    metadata = result["metadata"]
                    if metadata:
                        print(f"\n📊 元数据:")
                        print(f"  • 检索文档数: {metadata.get('num_retrieved_docs', 0)}")
                        print(f"  • 上下文长度: {metadata.get('context_length', 0)} 字符")
                        print(f"  • 回答长度: {metadata.get('response_length', 0)} 字符")
                else:
                    print(f"\n❌ 错误: {result['error']}")
            
            else:
                print("❌ 无效选择。请重试。")
                
        except KeyboardInterrupt:
            print("\n\n再见! 👋")
            break
        except Exception as e:
            print(f"\n❌ 意外错误: {str(e)}")


# ===== 程序入口点 =====
if __name__ == "__main__":
    # 1. 连接到你的数据库文件夹
    client = chromadb.PersistentClient(path="./chroma_db")

    # 2. 列出所有集合
    cols = client.list_collections()

    print(f"当前数据库中共有 {len(cols)} 个集合：")
    for c in cols:
        print(f" - 名称: [{c.name}]")
        print(f" - 数据量: {c.count()} 条")


    """
    当直接运行这个Python文件时，会执行main()函数
    这里启动了整个RAG系统的命令行界面
    """
    main()
