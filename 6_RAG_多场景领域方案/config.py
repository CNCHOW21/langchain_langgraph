"""
定义场景关键字，如果匹配返回标识，比如hr，it
"""
SCENES = {
    "hr": {
        "name": "人力资源政策",
        "keywords": ["请假", "年假", "入职", "离职"],
        "path": "./data/hr"
    },
    "it": {
        "name": "IT支持",
        "keywords": ["电脑", "网络", "账号", "打印机"],
        "path": "./data/it"
    },
    "finance": {
        "name": "财务报销",
        "keywords": ["报销", "发票", "差旅", "付款"],
        "path": "./data/finance"
    }
}
