
from pathlib import Path


def replace_string_in_txt(
    input_txt: str,
    old_string: str,
    new_string: str,
    output_txt: str = None,
):
    """
    逐行读取 txt 文件，将指定字符串替换为新字符串并保存。

    Args:
        input_txt: 输入 txt 文件路径
        old_string: 需要替换的字符串
        new_string: 替换后的字符串
        output_txt: 输出 txt 文件路径
                    None 时直接覆盖原文件
    """

    input_path = Path(input_txt)

    if not input_path.is_file():
        raise FileNotFoundError(f"文件不存在: {input_path}")

    if old_string == "":
        raise ValueError("待替换字符串不能为空")

    # 读取文件，保留原始换行符
    with input_path.open("r", encoding="utf-8", newline="") as f:
        lines = f.readlines()

    # 逐行替换
    new_lines = []
    replace_count = 0

    for line in lines:
        new_line = line.replace(old_string, new_string)

        replace_count += line.count(old_string)
        new_lines.append(new_line)

    # 输出路径：未指定时覆盖原文件
    output_path = Path(output_txt) if output_txt else input_path

    # 保存文件
    with output_path.open("w", encoding="utf-8", newline="") as f:
        f.writelines(new_lines)

    print(f"处理完成")
    print(f"输入文件: {input_path}")
    print(f"输出文件: {output_path}")
    print(f"替换次数: {replace_count}")


if __name__ == "__main__":
    replace_string_in_txt(
        input_txt="/data/database/aws_origin_sample/images/carpet_detection/date_20261201/total_images_path_info.txt",
        old_string="/data/database/aws_origin_sample/images",
        new_string="/data/database/aws_origin_sample/images/carpet_detection/date_20261201",
        output_txt=None,  # None 表示覆盖原文件
    )
