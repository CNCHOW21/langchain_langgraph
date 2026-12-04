agno-agi是轻量级的python框架，为构建多智能体系统（MAS）设计
github地址：https://github.com/agno-agi/agno

conda环境：agno

agentOS UI访问地址：https://os.agno.com/
选择chat

(RAG_scenes) C:\Users\Administrator>conda create -n agno python=3.12 -y
(RAG_scenes) C:\Users\Administrator>conda activate agno
(agno) C:\Users\Administrator>pip install -U agno openai ddgs 


(agno) C:\Users\Administrator>pip install wikipedia
(agno) C:\Users\Administrator>pip install qdrant-clien
(agno) C:\Users\Administrator>pip install fastembed
(agno) C:\Users\Administrator>pip install chromadb
(agno) C:\Users\Administrator>pip install pypdf
(agno) C:\Users\Administrator>pip install loadenv
(agno) C:\Users\Administrator>pip install fastapi
(agno) C:\Users\Administrator>pip install sqlalchemy
(agno) C:\Users\Administrator>pip install greenlet
(agno) C:\Users\Administrator>pip install python-multipart

本次导入的包版本：

(agno) C:\Users\Administrator>pip list
Package                                  Version
---------------------------------------- ----------
agno                                     3.3.0
agnoctl                                  0.2.1
aiohappyeyeballs                         2.7.1
aiohttp                                  3.14.5
aiohttp-retry                            2.9.1
aiosignal                                1.4.0
annotated-doc                            0.0.7
annotated-types                          0.8.0
anyio                                    4.16.0
attrs                                    26.1.0
bcrypt                                   5.1.0
beautifulsoup4                           4.15.0
build                                    1.6.1
certifi                                  2026.11.20
charset-normalizer                       3.5.3
chromadb                                 1.5.9
click                                    8.5.1
colorama                                 0.4.6
ddgs                                     9.16.1
docstring_parser                         0.18.0
durationpy                               0.12
fastapi                                  0.165.1
fastembed                                0.9.1
filelock                                 4.3.2
flatbuffers                              25.12.19
frozenlist                               1.8.0
fsspec                                   2026.9.0
googleapis-common-protos                 1.76.0
greenlet                                 3.5.6
grpcio                                   1.86.0
h11                                      0.16.0
h2                                       4.4.1
hf-xet                                   1.8.0
hpack                                    4.2.0
httpcore                                 1.0.9
httpcore2                                2.17.1
httptools                                0.9.0
httpx                                    0.29.0
httpx2                                   2.17.1
huggingface_hub                          1.33.0
hyperframe                               6.1.0
idna                                     3.20
importlib_resources                      7.1.0
jiter                                    0.19.0
jsonschema                               4.26.0
jsonschema-specifications                2025.9.1
kubernetes                               37.0.3
loadenv                                  0.1.1
loguru                                   0.7.3
lxml                                     6.2.1
markdown-it-py                           4.3.0
mdurl                                    0.1.2
mmh3                                     5.3.2
multidict                                7.2.1
numpy                                    2.5.5
oauthlib                                 4.0.1
onnxruntime                              1.32.0
openai                                   3.63.0
opentelemetry-api                        1.45.3
opentelemetry-exporter-otlp-common       0.66b3
opentelemetry-exporter-otlp-proto-common 1.45.3
opentelemetry-exporter-otlp-proto-grpc   1.45.3
opentelemetry-proto                      1.45.3
opentelemetry-sdk                        1.45.3
opentelemetry-semantic-conventions       0.66b3
orjson                                   3.13.0
overrides                                7.7.0
packaging                                26.3
pillow                                   13.0.0
pip                                      26.2.2
portalocker                              4.4.2
primp                                    2.0.2
prompt_toolkit                           3.0.53
propcache                                0.5.4
protobuf                                 7.36.2
py_rust_stemmers                         0.1.8
pybase64                                 1.5.2
pydantic                                 2.14.4
pydantic_core                            2.50.5
pydantic-settings                        2.16.4
Pygments                                 2.21.0
pypdf                                    7.2.0
PyPika                                   0.51.1
pyproject_hooks                          1.3.3
python-dateutil                          4.0.0
python-dotenv                            1.2.4
python-multipart                         0.0.34
PyYAML                                   6.0.4
qdrant-client                            1.20.0
questionary                              2.1.1
referencing                              0.37.0
requests                                 2.34.2
requests-oauthlib                        2.0.0
rich                                     15.0.0
rpds-py                                  2026.9.1
setuptools                               84.2.1
shellingham                              1.5.4
sniffio                                  1.3.1
soupsieve                                4.1.4
SQLAlchemy                               2.1.9
starlette                                1.10.0
tenacity                                 9.2.1
tokenizers                               0.23.3
tqdm                                     4.70.1
truststore                               0.10.5
typer                                    0.29.3
typing_extensions                        4.16.0
typing-inspection                        0.4.5
tzdata                                   2026.6
urllib3                                  2.8.0
uvicorn                                  0.55.0
watchfiles                               1.3.0
wcwidth                                  0.9.5
websocket-client                         1.9.2
websockets                               17.4
wheel                                    0.48.0
wikipedia                                1.4.0
win32_setctime                           1.2.1
yarl                                     1.25.1