最初提出是在CV领域，模型目的按照作者的原话是：

 > Our goal is to ensure that the network is able to increase its sensitivity to informative features so that they can be exploited by subsequent transformations, and to suppress less useful ones. （目的是希望提高网络对特征的敏感性，更好的利用特征并抑制不太有用的特征）

 于是便提出了以上的模型，如果放在推荐系统里面呢，上图的一些概念应该被替换：

1. H（高）、W（宽）应该被替换成Embedding_size
2. C（Channel）应该被替换成feature_num

![SENet](./SENet.png)

放在上面的例子里面，整个过程如下：

1. SENet就是把初始数据为(batch_size, feature_num, Embedding_size)的特征先压缩成(batch_size, feature_num, 1)接着拿着这个压缩的特征过一个两层MLP，最后用sigmoid输出，得到一个(batch_size, feature_num, 1)形式的权重。
2. 接着拿着这个权重分别乘回每一个聚合后的Embedding，得到新的聚合后的Embedding数据。
如果按照SENet的原文的理解，应当就是这么处理，不难看出来，其实就是给feature_num的每个特征不同的权重。因为在推荐系统中，feature_num可以类比成CV里面的Channel。

其实到这里就有一些疑问了：
1. 为什么SENet在论文中是压缩两个维度（H、W），而上面的流程只压缩了Embedding_size？
- 答：因为图片有长宽、相比于推荐系统多一个维度，所以原生的SENet需要压缩两个维度。并且由于是两个维度原文压缩使用是avg pooling，在推荐里面只有一个维度可以使用dense层代替。
 
 2. 为什么是给feature_num的每个特征不同的权重，而不是Embedding_size？不能做成给不同元素不同的权重吗？
 - 答：原生SENet目的是“解决卷积神经网络在处理图像时对于通道相关特征的建模能力不强的问题”，因此照搬过来的话就是给feature_num不同的权重。如果非要做成给不同元素不同的权重，即压缩成(batch_size, 1, Embedding_size)的形式，再做加权，个人认为也可以完全没有问题的。相当于是给不同的元素不同的权重。当然如果想做成gate net的形式也可以，那就是生成(batch_size, feature_num, Embedding_size)的tensor再做加权。
 
 3. 既然只加权不求和，理论上是不是可以在MLP里面就学习到这个信息，这么做会不会多余？
 - 答：理论上来说确实可以在MLP里面学习到这个权重信息。就像万能近似定理一样，你不能说MLP理论上什么都能做我就只用MLP，别的啥都不加。毕竟在有限的数据情况下，人为先验增加一些复杂的模型结构可以帮助模型更好的拟合。所以这么做多不多余，还得试了看有没有效果再说。不排除在某些场景下加了跟没加一样，没有什么区别（狗头）。
 
最后总结一下，SENet的样式可以加在任何一个网络里面，只要你想给某一个维度下不同元素不同的权重。值得注意的是这里只加权，不求和。至于选哪个维度（feature_num还是Embedding_size）下的元素给不同权重，根据具体的业务理解来选择。




> https://github.com/alibaba/EasyRec/blob/master/easy_rec/python/layers/senet.py
> http://dx.doi.org/10.1109/tpami.2019.2913372