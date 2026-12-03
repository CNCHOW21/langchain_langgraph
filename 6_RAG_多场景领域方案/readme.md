需求：项目中有时候会导致跨场景的知识库混乱，比如系统中进货订单，销售订单和商城进货订单，商城销售订单知识库混在一起，LLM在检索召回的不是该场景的文档，降低回答的准确性和可信度。
解决方案：
方案一：前置分类器+知识隔离
1. 可以设置前置场景分类器，用来区分用户的问题，属于进销存还是商城的模块
    1）通过bert分类模型增量微调，此方案需要准备充足的数据，泛化能力强
    2）通过关键字匹配，匹配成功后，返回场景标识
    3）LLM零样本分类，通过指定LLM的系统指令来区分业务模块，不过对于私有业务的区分度不高，需要做SFT有监督微调
2. 通过前置分类器完成分类后，区分是哪个场景后，在向量数据库中使用不同的collection来查询不同的场景库

方案二：元数据分类
在元数据中的chunks中的metadata中，为每个chunks添加场景的标识，此方案需要向量数据库（比如Milvus，Qdrant等）支持元数据过滤

方案三：查询改写
对于用户不明确的需求进行重写，再进行场景分类


============================================================================================================================================
conda环境：RAG_scenes

技术方案：前置分类器采用关键字匹配+LLM零样本分类，先通过关键字匹配，如果匹配不上通过LLM零样本分类来区分，使用llama-index框架搭建RAG私有知识库，向量数据库采用chroma

环境安装：
(base) C:\Users\Administrator>conda create -n RAG_scenes python=3.12 -y 
(base) C:\Users\Administrator>conda activate RAG_scenes
(RAG_scenes) C:\Users\Administrator>pip install dotenv
(RAG_scenes) C:\Users\Administrator>pip install openai
(RAG_scenes) C:\Users\Administrator>pip install llama-index
(RAG_scenes) C:\Users\Administrator>pip install llama-index-readers-file
(RAG_scenes) C:\Users\Administrator>pip install llama-index-vector-stores-chroma
(RAG_scenes) C:\Users\Administrator>pip install llama-index-llms-dashscope
(RAG_scenes) C:\Users\Administrator>pip install llama-index-embeddings-dashscope


