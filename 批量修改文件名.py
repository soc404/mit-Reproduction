import os

def rename_files(folder_path):
    """
    批量重命名文件，将 sceneXXXX_XX_inst_nostuff.pth 改为 sceneXXXX_XX.pth
    """
    # 获取文件夹中的所有文件
    files = os.listdir(folder_path)
    
    # 计数器，记录重命名的文件数量
    renamed_count = 0
    
    for filename in files:
        # 检查文件是否符合命名模式且以.pth结尾
        if filename.startswith('scene') and '_inst_nostuff.pth' in filename:
            # 提取场景编号部分（scene0011_00）
            scene_part = filename.split('_inst_nostuff.pth')[0]
            
            # 构建新的文件名
            new_filename = scene_part + '.pth'
            
            # 完整的旧文件路径和新文件路径
            old_filepath = os.path.join(folder_path, filename)
            new_filepath = os.path.join(folder_path, new_filename)
            
            # 重命名文件
            os.rename(old_filepath, new_filepath)
            print(f'重命名: {filename} -> {new_filename}')
            renamed_count += 1
    
    print(f'完成！共重命名了 {renamed_count} 个文件。')

# 使用方法
if __name__ == "__main__":
    # 替换为你的文件夹路径
    folder_path = r'/home/zbq/data/ScanNet/val/'
    rename_files(folder_path)