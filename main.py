import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from src.web.app import create_app

def main():
    parser = argparse.ArgumentParser(description='基于深度学习的遥感图像建筑物提取系统')
    parser.add_argument('--mode', type=str, default='web', choices=['web', 'train', 'predict'],
                        help='运行模式: web (Web服务), train (模型训练), predict (单图预测)')
    parser.add_argument('--host', type=str, default='127.0.0.1', help='Web服务主机地址')
    parser.add_argument('--port', type=int, default=5000, help='Web服务端口')
    parser.add_argument('--debug', action='store_true', help='调试模式')
    parser.add_argument('--image', type=str, help='预测模式下的图像路径')
    parser.add_argument('--model', type=str, help='训练/预测使用的模型路径')
    parser.add_argument('--epochs', type=int, default=Config.EPOCHS, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=Config.BATCH_SIZE, help='批次大小')
    
    args = parser.parse_args()
    
    Config.create_directories()
    
    if args.mode == 'web':
        app = create_app()
        app.run(host=args.host, port=args.port, debug=args.debug)
    elif args.mode == 'train':
        from src.model.train import train_model
        train_model(epochs=args.epochs, batch_size=args.batch_size, model_path=args.model)
    elif args.mode == 'predict':
        if not args.image:
            print("错误: 预测模式需要指定 --image 参数")
            return
        from src.model.predict import predict_image
        predict_image(args.image, model_path=args.model)

if __name__ == '__main__':
    main()
