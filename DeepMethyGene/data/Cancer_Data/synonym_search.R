# =========================================================
# 基因同义词搜索
# =========================================================
#
# synonym.search(gene.list.org, gene.list.alt)
#   利用 NCBI Homo_sapiens.gene_info 中的基因同义词表，
#   将 gene.list.alt 中的基因名映射到 gene.list.org 的命名体系，
#   最大化两个基因列表的重叠。
#
# 输入: gene.list.org - 参考基因列表 (如启动子区域基因)
#       gene.list.alt  - 待转换基因列表 (如表达数据基因)
# 输出: 转换后的 gene.list.alt (尽量匹配 gene.list.org 的命名)
#
# 依赖: Homo_sapiens.gene_info (NCBI 基因信息文件)

synonym.search <- function(gene.list.org, gene.list.alt) {
  ncbi<- read.delim("../Homo_sapiens.gene_info", header=TRUE, sep = "\t")
  
  ncbi$Synonyms <- as.character(ncbi$Synonyms)
  
  syn.symbol <- sapply(1:nrow(ncbi), function(i) unlist(strsplit(ncbi$Synonyms[i], "[|]")))
  
  
  all.symbol <- sapply(1:nrow(ncbi), function(i) c(as.character(ncbi$Symbol[i]),syn.symbol[[i]]))
  df <- data.frame(value = unlist(all.symbol),
                   index = rep(seq_along(all.symbol), lapply(all.symbol, length)))
  find.idx <- function(val)df$index[match(val, df$value)]
  #load("genome.list.Rdata")
  #gene.list.org <- gene.list2
  gene.list.org <- as.character(gene.list.org)
  #load("gene.probe.annotation.Rdata")
  #gene.list.alt <- gene.probe.annotation$gene.name# try to the most match to org.gene.list
  gene.list.alt <- as.character(gene.list.alt)
  
  unmatched.org<- gene.list.org[!gene.list.org %in%gene.list.alt]
  unmatched.alt <- gene.list.alt[!gene.list.alt %in% gene.list.org]
  
  
  unmatched.org.id <- find.idx(unmatched.org)
  #any(is.na(unmatched.org.id))
  unmatched.alt.id <- find.idx(unmatched.alt)
  
  df2=data.frame(id=unmatched.org.id[unmatched.org.id%in% unmatched.alt.id],gene.name=unmatched.org[unmatched.org.id%in% unmatched.alt.id])
  df2<- df2[!is.na(df2$id),]
  
  
  ind<- unmatched.alt.id[unmatched.alt.id%in% df2$id]
  unmatched.alt.new <- unmatched.alt
  unmatched.alt.new[unmatched.alt.id%in% df2$id] <- as.character(df2[match(ind,   df2$id),2])
  #unmatched.alt.new[unmatched.alt.id%in% df2$id][1:5]
  #unmatched.alt[unmatched.alt.id%in% df2$id][1:5]
  #find.idx(unmatched.alt.new[unmatched.alt.id%in% df2$id][1:5])
  #find.idx(unmatched.alt[unmatched.alt.id%in% df2$id][1:5])
  
  gene.list.alt.new<- gene.list.alt
  gene.list.alt.new[!gene.list.alt %in% gene.list.org] <- unmatched.alt.new
   gene.list.alt.new
}
#sum(gene.list.org %in%gene.list.alt.new)
#gene.probe.annotation$new.gene.name<-synonym.search(gene.list2,gene.probe.annotation$gene.name)
# save(gene.probe.annotation, file="gene.probe.annotation2.Rdata")