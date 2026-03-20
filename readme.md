构建一个“校园图文统一检索系统”。

系统支持以下四类检索：

（一）文本查文本
（二）文本查图片
（三）图片查图片
（四）图片查文本

底层统一使用 CLIP 投影空间向量，数据库统一使用 PostgreSQL + pgvector，前端使用 Streamlit 做最小演示。

我要做什么？
（一）能够从 CSV 和本地图片目录读取原始数据
（二）能够把文本和图片编码为同一向量空间中的 512 维向量
（三）能够将节点写入 nodes 表
（四）能够根据文本或图片输入进行相似度检索
（五）能够在前端页面展示检索结果

我不做什么？
（一）不做 edges 表
（二）不做图关系推理
（三）不做复杂 router
（四）不做多 chain 架构
（五）不做 Agent
（六）不做复杂多轮对话
（七）不做检索增强生成的复杂编排
（八）不做多模型切换
（九）不做权限系统
（十）不做线上部署优化

# 目录配置

（一）项目根目录
README.md
requirements.txt
.env.example

（二）应用目录
app/
app.py

（三）配置目录
config/
settings.py

（四）领域模型目录
domain/
models.py

（五）基础设施目录
infra/
db/
postgres.py
vector_store.py
vision/
clip_embedder.py

（六）数据导入目录
ingest/
load_texts.py
load_images.py
build_dataset.py

（七）服务目录
services/
retrieval_service.py

（八）脚本目录
scripts/
init_db.py
build_index.py
demo_query.py

（九）工具目录
utils/
file_utils.py
image_utils.py

（十）测试目录
tests/
test_embedder.py
test_vector_store.py
test_retrieval.py

# 任务拆解总览

一、README.md

任务：
项目说明文档。

只负责：
（一）说明项目目标
（二）说明目录结构
（三）说明环境安装方法
（四）说明数据库初始化方法
（五）说明构建索引方法
（六）说明运行前端方法
（七）说明常见报错排查

不负责：
任何程序逻辑。

二、requirements.txt

任务：
依赖管理清单。

只负责：
（一）列出 Python 依赖包
（二）固定关键依赖版本

不负责：
配置逻辑、安装逻辑、运行逻辑。

三、.env.example

任务：
环境变量模板文件。

只负责：
（一）给出数据库连接模板
（二）给出模型名模板
（三）给出数据路径模板
（四）给出前端默认参数模板

不负责：
真实敏感信息存储。

第四章 config 目录文件任务规划

一、config/settings.py

任务：
全项目统一配置中心。

职责拆分：

（一）读取环境变量
读取数据库地址、模型名称、默认路径、默认 top_k、设备类型等配置。

（二）提供默认值
当环境变量缺失时，给出合理默认值。

（三）做配置校验
比如检查 top_k 是否为正整数，模型名是否为空，路径是否存在或可推断。

（四）导出配置对象
供其他模块统一调用。

建议包含的配置项：

APP_NAME

DEBUG

DATABASE_URL

CLIP_MODEL_NAME

DEVICE

DATA_ROOT

TEXT_CSV_PATH

IMAGE_CSV_PATH

IMAGE_DIR

DEFAULT_TOP_K

EMBEDDING_DIM

STREAMLIT_PAGE_TITLE

不负责：
（一）数据库连接创建
（二）模型加载
（三）数据清洗
（四）业务逻辑

第五章 domain 目录文件任务规划

一、domain/models.py

任务：
定义领域数据结构。

职责拆分：

（一）定义文本记录模型
例如 TextRecord，表示一条待入库文本数据。

建议字段：

id

label

content

metadata

（二）定义图片记录模型
例如 ImageRecord，表示一条待入库图片数据。

建议字段：

id

label

uri

content

metadata

（三）定义节点模型
例如 Node，表示数据库中统一存储的节点。

建议字段：

id

type

label

content

uri

metadata

embedding

created_at

（四）定义检索结果模型
例如 SearchResult。

建议字段：

id

type

label

content

uri

metadata

score

（五）定义查询请求模型
例如 TextQueryRequest、ImageQueryRequest。

不负责：
（一）数据库操作
（二）模型编码
（三）前端展示
（四）CSV 解析

第六章 infra/db 目录文件任务规划

一、infra/db/postgres.py

任务：
统一管理 PostgreSQL 连接池。

职责拆分：

（一）创建连接池
使用 asyncpg 创建 pool。

（二）连接初始化
在 init 回调中注册 json/jsonb codec。

（三）提供连接池获取接口
比如 get_pool()。

（四）提供关闭连接池接口
比如 close_pool()。

（五）封装基础连接状态检查
比如是否已初始化。

必须做到：

连接池只初始化一次

支持在项目启动时初始化

支持在项目结束时释放

不负责：
（一）建表 SQL
（二）检索 SQL
（三）向量转换
（四）业务逻辑

二、infra/db/vector_store.py

任务：
统一管理 nodes 表的所有数据库读写。

职责拆分：

（一）建表
提供 create_nodes_table() 方法。

（二）清表
提供 clear_nodes() 方法。

（三）单条写入节点
提供 upsert_node() 方法。

（四）批量写入节点
提供 batch_upsert_nodes() 方法。

（五）根据向量相似度检索
提供 search_similar() 方法。

（六）按 id 获取节点
提供 get_node_by_id() 方法。

（七）统计节点数量
提供 count_nodes() 方法。

（八）删除节点
提供 delete_node() 方法。

（九）向量字符串转换
负责 list[float] 到 pgvector 字符串的转换。

（十）结果行到领域模型的转换
把数据库返回结果转为 SearchResult 或 Node 对象。

关键设计原则：

只操作一个表 nodes

只操作一个向量列 embedding

metadata 在业务层永远视为 dict

JSONB codec 在连接层解决

相似度检索统一走一个 search_similar()

建议 search_similar 支持的参数：

query_embedding

top_k

node_type 可选

score_threshold 可选

不负责：
（一）图片读取
（二）文本编码
（三）CSV 导入
（四）前端渲染

第七章 infra/vision 目录文件任务规划

一、infra/vision/clip_embedder.py

任务：
统一管理 CLIP 模型加载和图文编码。

职责拆分：

（一）加载完整 CLIPModel
不能只加载视觉分支，必须能做文本和图片统一投影。

（二）加载 processor
统一做文本和图片预处理。

（三）模型单例缓存
避免重复加载模型。

（四）设备管理
支持 cpu/cuda 自动选择。

（五）文本编码
提供 embed_text(text)。

输入：
字符串文本。

输出：
512 维 list[float]。

（六）图片编码
提供 embed_image_bytes(image_bytes) 或 embed_image_path(image_path)。

输入：
图片字节流或图片路径。

输出：
512 维 list[float]。

（七）向量归一化
编码输出后做 L2 normalize，保证余弦检索一致性。

（八）输入合法性检查
空文本、空图片、损坏图片都要报明确错误。

不负责：
（一）数据库写入
（二）CSV 读取
（三）前端逻辑
（四）查询排序

第八章 ingest 目录文件任务规划

一、ingest/load_texts.py

任务：
读取文本 CSV，解析成标准文本记录列表。

职责拆分：

（一）读取 CSV 文件
（二）识别列名
（三）做空值处理
（四）构造 TextRecord 列表
（五）补充 metadata
（六）必要时生成默认 id

建议输入：
text_csv_path

建议输出：
List[TextRecord]

不负责：
（一）图片处理
（二）模型编码
（三）数据库入库

二、ingest/load_images.py

任务：
读取图片 CSV 和图片目录，解析成标准图片记录列表。

职责拆分：

（一）读取图片描述 CSV
（二）定位图片文件
（三）校验图片路径是否存在
（四）构造 ImageRecord 列表
（五）补充 metadata，比如文件名、尺寸、来源

建议输入：
image_csv_path
image_dir

建议输出：
List[ImageRecord]

不负责：
（一）文本 CSV 读取
（二）数据库写入
（三）图像编码

三、ingest/build_dataset.py

任务：
把文本记录和图片记录汇总成统一待入库数据集。

职责拆分：

（一）调用 load_texts()
（二）调用 load_images()
（三）对两类记录做统一整理
（四）输出一个标准列表供 build_index 使用
（五）可做数据统计汇总

建议输出：

texts

images

summary

不负责：
（一）数据库建表
（二）模型编码
（三）相似度查询

第九章 services 目录文件任务规划

一、services/retrieval_service.py

任务：
统一提供业务级检索接口。

职责拆分：

（一）文本查询接口
search_by_text(text, top_k, node_type=None)

流程：
文本输入
调用 embedder.embed_text()
调用 vector_store.search_similar()
返回 SearchResult 列表

（二）图片查询接口
search_by_image(image_path 或 image_bytes, top_k, node_type=None)

流程：
图片输入
调用 embedder.embed_image_xxx()
调用 vector_store.search_similar()
返回 SearchResult 列表

（三）统一结果整理
比如空结果处理、分数裁剪、字段补齐。

（四）统一异常包装
把底层模型异常、数据库异常包装成更清晰的业务异常信息。

（五）可选的混合检索接口
如果后续需要，可以预留 hybrid_search，但第一版可以先空着。

不负责：
（一）数据库连接初始化
（二）表结构定义
（三）前端页面组件
（四）CSV 导入

第十章 scripts 目录文件任务规划

一、scripts/init_db.py

任务：
命令行初始化数据库。

职责拆分：

（一）读取配置
（二）初始化连接池
（三）创建 nodes 表
（四）创建向量索引
（五）输出初始化结果日志

必须做到：

可重复执行

不重复报错

明确打印成功或失败信息

不负责：
（一）批量入库
（二）检索测试
（三）前端调用

二、scripts/build_index.py

任务：
命令行构建索引并导入数据。

职责拆分：

（一）读取配置
（二）加载文本数据集
（三）加载图片数据集
（四）初始化 CLIP embedder
（五）逐条或批量生成 embedding
（六）调用 vector_store 写入 nodes 表
（七）输出构建进度和统计结果

建议增加的能力：

支持只导文本

支持只导图片

支持全量导入

支持清表后重建

支持 dry-run 统计

不负责：
（一）数据库建表
（二）前端展示
（三）实时查询

三、scripts/demo_query.py

任务：
命令行快速验证检索能力。

职责拆分：

（一）支持输入文本测试
（二）支持输入图片路径测试
（三）打印检索结果
（四）打印分数
（五）打印命中的 type、label、uri、content 摘要

这个文件的价值很大，因为它能在不启动前端的情况下验证检索链路是否通。

不负责：
（一）数据导入
（二）建表
（三）页面展示

第十一章 app 目录文件任务规划

一、app/app.py

任务：
提供一个最小可演示前端。

职责拆分：

（一）页面初始化
设置标题、布局、说明。

（二）文本检索区域
输入框
查询按钮
top_k 选择
类型过滤选择

（三）图片检索区域
上传图片
查询按钮
top_k 选择
类型过滤选择

（四）结果展示区域
展示命中结果列表。

文本结果显示：

label

content 摘要

score

metadata

图片结果显示：

图片预览

label

uri 或文件路径

score

metadata

（五）错误提示区域
比如模型未加载、数据库未初始化、图片格式错误等。

（六）可选调试信息
显示当前模型名、数据库状态、命中数。

前端原则：

页面逻辑尽量薄

不直接写 SQL

不直接操作模型

只调用 retrieval_service

不负责：
（一）数据库建表
（二）索引构建
（三）CSV 读取
（四）底层模型管理

第十二章 utils 目录文件任务规划

一、utils/file_utils.py

任务：
提供文件路径和目录相关辅助函数。

职责拆分：

（一）检查路径是否存在
（二）创建目录
（三）拼接标准路径
（四）获取文件扩展名
（五）遍历文件列表

不负责：
业务逻辑。

二、utils/image_utils.py

任务：
提供图片相关通用函数。

职责拆分：

（一）读取图片字节
（二）校验图片是否可打开
（三）获取图片尺寸
（四）生成缩略信息
（五）图片格式标准化辅助

不负责：
模型编码、数据库写入、查询。

第十三章 tests 目录文件任务规划

一、tests/test_embedder.py

任务：
测试 CLIP 编码模块。

测试点：

（一）文本编码返回 list
（二）文本编码长度为 512
（三）图片编码返回 list
（四）图片编码长度为 512
（五）空文本时报错
（六）损坏图片时报错

二、tests/test_vector_store.py

任务：
测试数据库向量存储模块。

测试点：

（一）建表成功
（二）单条 upsert 成功
（三）批量 upsert 成功
（四）count_nodes 正确
（五）search_similar 返回结果正确
（六）metadata 类型保持为 dict

三、tests/test_retrieval.py

任务：
测试业务检索服务。

测试点：

（一）文本检索流程通
（二）图片检索流程通
（三）类型过滤有效
（四）top_k 生效
（五）空结果返回合理

第十四章 数据库表任务定义

一、只保留一张表

表名：
nodes

二、表字段职责定义

（一）id
唯一主键。
用于标识节点。

（二）type
节点类型。
只允许 text 或 image。

（三）label
节点展示名称。

（四）content
文本节点正文，或图片节点描述文本。

（五）uri
图片节点的文件路径、URL 或资源定位。
文本节点通常为 null。

（六）metadata
扩展信息。
始终在业务层视为 dict。

（七）embedding
统一向量列。
所有文本和图片都写到这一个字段。

（八）created_at
创建时间。

三、不再保留的字段

（一）embedding_text
（二）embedding_image
（三）edges 表相关字段
（四）weight
（五）rel_type

第十五章 文件之间的调用关系

一、调用主链路

（一）init_db.py
settings.py
postgres.py
vector_store.py

（二）build_index.py
settings.py
build_dataset.py
load_texts.py
load_images.py
clip_embedder.py
postgres.py
vector_store.py
models.py
image_utils.py

（三）demo_query.py
settings.py
clip_embedder.py
postgres.py
vector_store.py
retrieval_service.py

（四）app.py
settings.py
retrieval_service.py

# 调用关系

一、调用主链路

（一）init_db.py
settings.py
postgres.py
vector_store.py

（二）build_index.py
settings.py
build_dataset.py
load_texts.py
load_images.py
clip_embedder.py
postgres.py
vector_store.py
models.py
image_utils.py

（三）demo_query.py
settings.py
clip_embedder.py
postgres.py
vector_store.py
retrieval_service.py

（四）app.py
settings.py
retrieval_service.py

# 常用的命令

## docker 

容器名：campus-pg ✅
宿主机连接地址：localhost:5432 ✅
数据库名：campus_rag ✅
用户名 / 密码：postgres/postgres ✅

docker exec -it campus-pg psql -U postgres
#进入运行中的 campus-pg 容器
#并且登录 PostgreSQL（默认用户 postgres，密码也是 postgres）


CREATE DATABASE campus_rag;  --  创建 campus_rag 数据库
DROP DATABASE IF EXISTS campus_guide;  --  删除数据库
\c campus_guide  -- 进入 campus_rag 数据库
\l  -- 查看数据库列表，确认 campus_rag 已存在
DROP TABLE IF EXISTS text_nodes CASCADE;  --  删除表
\q  -- 退出 psql
exit -- 退出容器


# 服务关系

（一）retrieval_service.py 依赖
clip_embedder.py
vector_store.py

（二）vector_store.py 依赖
postgres.py
models.py

（三）build_dataset.py 依赖
load_texts.py
load_images.py
models.py

# 开发顺序

一、先写 settings.py
二、再写 models.py
三、再写 postgres.py

四、再写 clip_embedder.py

五、再写 vector_store.py

六、再写 init_db.py
七、再写 load_texts.py
八、再写 load_images.py
九、再写 build_dataset.py

十、再写 build_index.py

十一、再写 retrieval_service.py
十二、再写 demo_query.py
十三、最后写 app.py
十四、最后补 tests

# 确认的关键决策

一、你是否接受只保留一个 nodes 表
二、你是否接受只保留一个 embedding 列
三、你是否接受第一版先不接入 LLM
四、你是否接受先做最小前端，不做复杂页面
五、你是否接受把旧项目所有 chains、router、edges 思路全部废弃
六、你是否接受新项目目录就按我上面这套来


