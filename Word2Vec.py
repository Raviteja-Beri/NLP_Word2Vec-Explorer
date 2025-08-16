import nltk

from gensim.models import Word2Vec
from nltk.corpus import stopwords

import re

content = """India, a land of vibrant cultural diversity and rapid economic growth, 
               exemplifies a unique blend of tradition and modernity. 
               Its culture is a rich tapestry woven from ancient traditions, 
               diverse languages, religions, and art forms. Festivals like Diwali and Holi, 
               classical music, dance forms such as Bharatanatyam, 
               and a culinary heritage spanning spicy curries to sweet delicacies reflect India's pluralistic identity. 
               The economy, one of the world’s fastest-growing, is projected to be the third-largest by 2030, 
               driven by sectors like technology, manufacturing, and services. 
               Initiatives like "Make in India" and digital transformation through programs like,
               Digital India have boosted foreign investment and innovation. India’s youthful workforce, 
               with a median age of 28, fuels its economic dynamism, 
               while reforms in taxation and infrastructure enhance global competitiveness. 
               Despite challenges like income inequality and rural development, 
               India’s commitment to sustainable growth and cultural preservation remains steadfast. 
               Its global influence, rooted in its cultural soft power and economic potential, 
               continues to rise, positioning India as a pivotal player in the 21st-century global landscape, 
               balancing heritage with progress."""
     
# text preprocessing the data
text = re.sub(r'\[[0-9]*\]',' ',content)
text = re.sub(r'\s+',' ',text)
text = text.lower()
text = re.sub(r'\d',' ',text)
text = re.sub(r'\s+',' ',text)


# Preparing the dataset
sentences = nltk.sent_tokenize(text)

sentences = [nltk.word_tokenize(sentence) for sentence in sentences]

for i in range(len(sentences)):
    sentences[i] = [word for word in sentences[i] if word not in stopwords.words('english')]
    
model = Word2Vec(sentences, min_count=1)

words = model.wv.index_to_key

# Finding Word Vectors
vector = model.wv['india']

similar1 = model.wv.most_similar('economy')

similar2 = model.wv.most_similar('culture')

similar3 = model.wv.most_similar('india')

print(similar1)
print(similar2)
print(similar3)
