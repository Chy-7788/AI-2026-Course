# 上游依赖

CLFA/Face-Anonymization：https://github.com/parham1998/Face-Anonymization ，固定commit 288509b688377e5140e0b14b13c3ce5a578b7a95。

LivePortrait：https://github.com/KlingAIResearch/LivePortrait ，固定commit 9b294b3d0536135442ea73cb01e6cb3ca7029dd3。权重仓库KlingTeam/LivePortrait固定revision 82a4fa6735ca58432b6ce39301b4b9ee066dea47。

本包不内置上述第三方仓库。restore_upstream.py从固定上游快照取必要文件，保留上游根许可证文件，对CLFA应用本项目两处兼容补丁，再逐文件校验。上游代码与模型适用各自条款，本仓库不为它们另行声明统一许可证。课程FFHQ原图、教师图、测试图和提交CSV均未收入本代码包。

评价工具MediaPipe、DECA、ArcFace、FaceNet、LPIPS和FaceQnet的作用见docs/METHOD.md与正式指标。它们不是071学生生成过程的全部必需模型，额外评价资产需按原工具来源取得。
