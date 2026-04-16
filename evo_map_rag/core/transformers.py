import abc
from typing import Any, Optional

class BaseTransformer(abc.ABC):
    """所有查询转换器的抽象基类"""
    
    @abc.abstractmethod
    async def transform(self, query: str) -> str:
        """将原始查询转换为增强后的查询"""
        pass

class HyDETransformer(BaseTransformer):
    """
    HyDE (Hypothetical Document Embeddings) 实现。
    通过 LLM 生成一个虚构的、理想化的文档回答，然后使用该回答进行检索。
    """
    def __init__(self, llm_client: Any, prompt_template: Optional[str] = None):
        self.llm_client = llm_client
        self.prompt_template = prompt_template or (
            "Given the following question, write a hypothetical answer that would be "
            "highly relevant to the question. \n\n"
            "Question: {query}\n\n"
            "Hypothetical Answer:"
        )

    async def transform(self, query: str) -> str:
        """
        使用 LLM 生成虚构文档。
        注意：在生产环境中，这里会调用真正的 LLM API。
        """
        if not self.llm_client:
            return query
            
        prompt = self.prompt_template.format(query=query)
        # 模拟 LLM 调用
        # 在实际应用中，这里应该是: response = await self.llm_client.generate(prompt)
        # 为了演示，我们假设它返回一个增强后的文本
        hypothetical_doc = await self.llm_client.generate(prompt)
        return hypothetical_doc

class IdentityTransformer(BaseTransformer):
    """不做任何转换的恒等转换器"""
    async def transform(self, query: str) -> str:
        return query
