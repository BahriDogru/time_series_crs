import time
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 500)

##########################################
# Loading Dataset
#########################################

train = pd.read_csv("datasets/demand_forecasting/train.csv", parse_dates=["date"])
test = pd.read_csv("datasets/demand_forecasting/test.csv", parse_dates=["date"])

df = pd.concat([train, test], sort=False)
df.head()


df['store'].nunique()
df['item'].nunique()

df.groupby(['store', 'item']).agg({'sales': 'sum'})
df.groupby(['store', 'item']).agg({'sales': ['count', 'mean', 'median', 'std']})


##########################################
# FEATURE ENGINEERING
#########################################


def create_date_features(dataframe):
    dataframe['month'] = dataframe.date.dt.month
    dataframe['day_of_month'] = dataframe.date.dt.day
    dataframe['day_of_year'] = dataframe.date.dt.dayofyear
    dataframe['week_of_year'] = dataframe.date.dt.isocalendar().week
    dataframe['day_of_week'] = dataframe.date.dt.dayofweek
    dataframe['year'] = dataframe.date.dt.year
    dataframe['is_weekend'] = dataframe.date.dt.weekday // 4
    dataframe['is_month_start'] = dataframe.date.dt.is_month_start.astype(int)
    dataframe['is_month_end'] = dataframe.date.dt.is_month_end.astype(int)

    return dataframe


df = create_date_features(df)

df.groupby(['store', 'item', 'month']).agg({'sales': ['sum', 'mean', 'median', 'std']})

##########################################
# RANDOM NOISE
#########################################

def random_noise(dataframe):
    return np.random.normal(scale=1.6, size=(len(dataframe)))

#############################################################
# LAG/SHIFTED ENGINEERING (Gecikme/Değiştirilmiş Özellikler)
#############################################################
# Burada target değişkenine göre değişkenler üreteceğiz.
# Bu yüzden verilerin tarihsel olarak sıralı olması gerekiyor. Ayrıca varsa diğer önemli olan değişkenlerinde sıralı olması gerekiyor.

df.sort_values(by=['store', 'item', 'date'], inplace=True, axis=0)

pd.DataFrame({"sales": df["sales"].values[0:10],
              "lag1": df["sales"].shift(1).values[0:10],
              "lag2": df["sales"].shift(2).values[0:10],
              "lag3": df["sales"].shift(3).values[0:10],
              "lag4": df["sales"].shift(4).values[0:10]})

df.groupby(["store", "item"])['sales'].head()

df.groupby(["store", "item"])['sales'].transform(lambda x: x.shift(1))

# Burada shift() fonksiyonu önceki değeri baz alarak gecikmeli (lag) değişkenler oluşturmamızı sağlıyor.
# Bizim problemimizde ileriye dönük 3 aylık bir forcasting yapacağımız için lag'lar 3 ay geri veya 3 aylık periyotlar olacak şekilde verilmeli.
# O yüzden lag'ları [91, 98, 105, 112, 119, 126, 182, 364, 546, 728] şeklinde veriyoruz.
# Burada 91 gün öncesi test verisindeki ile NaN sales değişkenine denk geliyor. oradan başlayarak kademeli olarak
# trend ve mevsimselliği yakalamak için lag oluşturuyoruz. Aslında tam olarak yakalamak değilde modele bu örüntüyü öğretmek istiyoruz.

def lag_features(dataframe, lags):
    for lag in lags:
        dataframe['sales_lag_' + str(lag)] = (dataframe.groupby(['store', 'item'])['sales'].transform(
                                              lambda x: x.shift(lag) ) + random_noise(dataframe))
    return dataframe


df = lag_features(df, lags=[91, 98, 105, 112, 119, 126, 182, 364, 546, 728])
df

######################################
# Rolling Mean Features
######################################
# Burada Smoothing yöntemlerinde de gördüğümüz hareketli ortalama yani target'ın yarın ki değerini bulmak için 2-3 vs gün geriden değerleri alarak onların ortalamasıdır demek.
# Burada farklı sayılar farklı aralıklar denenebilir. Denemeler sonucunda en iyi sonucu verenler kullaanılabilir.
# Hareketli ortlama değişkenlerini oluşturmak için 'rolling' fonksiyonunu kullanacağız.
# Bu fonksiyon window yani KENDİSİ DAHİL kaç adet önceki gözlemin ortalamasını alayım değidimiz değişken.
# yanlız şöyle bir sorun olabilir, biz yarının tahhmini yapmak isterken yarının değeri + 3 gün öncesi
# yaptığımız da mantıksal bir hata yapmış oluyoruz. Bu yüzden 1 shift geriden  alarak rolling işlemini yapmaak daha tutarlı olacaktır.


pd.DataFrame({"sales": df["sales"].values[0:10],
              "roll2": df["sales"].rolling(window=2).mean().values[0:10],
              "roll3": df["sales"].rolling(window=3).mean().values[0:10],
              "roll5": df["sales"].rolling(window=5).mean().values[0:10]})

pd.DataFrame({"sales": df["sales"].values[0:10],
              "roll2": df["sales"].shift(1).rolling(window=2).mean().values[0:10],
              "roll3": df["sales"].shift(1).rolling(window=3).mean().values[0:10],
              "roll5": df["sales"].shift(1).rolling(window=5).mean().values[0:10]})


def roll_mean_features(dataframe, windows):
    for window in windows:
        dataframe['sale_roll_mean_' + str(window)] = (dataframe.groupby(['store', 'item'])['sales'].
                                               transform(lambda x: x.shift(1).rolling(window=window, min_periods=10, win_type='triang').mean()
                                                                   ) + random_noise(dataframe))
    return dataframe


df = roll_mean_features(df, windows=[365, 546])



######################################
# Exponentially Weighted Mean Features
######################################
# Ağırlıklı ortalama daha yakındaki gözlemlere daha fazla ağırlık verecek şekilde çalışır.


pd.DataFrame({"sales": df["sales"].values[0:10],
              "roll2": df["sales"].shift(1).rolling(window=2).mean().values[0:10],
              "ewm099": df["sales"].shift(1).ewm(alpha=0.99).mean().values[0:10],
              "ewm095": df["sales"].shift(1).ewm(alpha=0.95).mean().values[0:10],
              "ewm07": df["sales"].shift(1).ewm(alpha=0.7).mean().values[0:10],
              "ewm02": df["sales"].shift(1).ewm(alpha=0.1).mean().values[0:10]})

def ewm_features(dataframe, alphas, lags):
    for alpha in alphas:
        for lag in lags:
            dataframe['sales_ewm_alpha_' + str(alpha).replace(".", "") + "_lag_" + str(lag)] = \
                dataframe.groupby(["store", "item"])['sales'].transform(lambda x: x.shift(lag).ewm(alpha=alpha).mean())
    return dataframe

alphas = [0.95, 0.9, 0.8, 0.7, 0.5]
lags = [91, 98, 105, 112, 180, 270, 365, 546, 728]

df = ewm_features(df, alphas, lags)
df.head()

########################
# One-Hot Encoding
########################

df = pd.get_dummies(df, columns=['store', 'item', 'day_of_week', 'month'])
df.shape


########################
# Converting sales to log(1+sales)
########################

df['sales'] = np.log1p(df["sales"].values)


#####################################################
# Model
#####################################################

########################
# Custom Cost Function
########################

# MAE, MSE, RMSE, SSE

# MAE: mean absolute error
# MAPE: mean absolute percentage error
# SMAPE: Symmetric mean absolute percentage error (adjusted MAPE)

# Burada kendi custom değerlendirme fonksiyonumuzu oluşturuyoruz.


def smape(preds, target):
    n = len(preds)
    masked_arr = ~((preds == 0) & (target == 0))
    preds, target = preds[masked_arr], target[masked_arr]
    num = np.abs(preds - target)
    denom = np.abs(preds) + np.abs(target)
    smape_val = (200 * np.sum(num / denom)) / n
    return smape_val


def lgbm_smape(preds, train_data):
    labels = train_data.get_label()
    smape_val = smape(np.expm1(preds), np.expm1(labels))
    return 'SMAPE', smape_val, False




############################
# Time-Based Validation Sets
############################

# 2017'nin başına kadar(2016'nın sonuna kadar) train seti.
train = df.loc[(df["date"] < "2017-01-01"), : ]

# 2017'nin ilk 3 ayı validation seti.
val = df.loc[(df["date"] >= "2017-01-01") & (df["date"] < "2017-04-01"), : ]

Y_train = train["sales"]
X_train = train.drop(["sales", "date", "id", "year"], axis=1)

Y_val = val["sales"]
X_val = val.drop(["sales", "date", "id", "year"], axis=1)

Y_train.shape, X_train.shape, Y_val.shape, X_val.shape
# ((730500,), (730500, 142), (45000,), (45000, 142))



##########################################
# LightGBM ile Zaman Serisi Modeli
##########################################

# !pip install lightgbm
# conda install lightgbm

# LightGBM parameters
lgb_params = {'num_leaves': 10,
              'learning_rate': 0.02,
              'feature_fraction': 0.8,
              'max_depth': 5,
              'verbose': 0,
              'num_boost_round': 1000,
              'early_stopping_rounds': 200,
              'nthread': -1}

# metric mae: l1, absolute loss, mean_absolute_error, regression_l1
# mse: l2, square loss, mean_squared_error, mse, regression_l2, regression
# rmse, root square loss, root_mean_squared_error, l2_root
# mape, MAPE loss, mean_absolute_percentage_error

# num_leaves: bir ağaçtaki maksimum yaprak sayısı
# learning_rate: shrinkage_rate, eta
# feature_fraction: rf'nin random subspace özelliği. her iterasyonda rastgele göz önünde bulundurulacak değişken sayısı.
# max_depth: maksimum derinlik
# num_boost_round: n_estimators, number of boosting iterations. En az 10000-15000 civarı yapmak lazım.

# early_stopping_rounds: validasyon setindeki metrik belirli bir early_stopping_rounds'da ilerlemiyorsa yani
# hata düşmüyorsa modellemeyi durdur.
# hem train süresini kısaltır hem de overfit'e engel olur.
# nthread: num_thread, nthread, nthreads, n_jobs

cols = [col for col in train.columns if col not in ['date', 'id', "sales", "year"]]


lgbtrain = lgb.Dataset(data=X_train, label=Y_train, feature_name=cols)

lgbval = lgb.Dataset(data=X_val, label=Y_val, feature_name=cols, reference=lgbtrain)

model = lgb.train(lgb_params, lgbtrain,
                  valid_sets=[lgbtrain, lgbval],
                  num_boost_round=lgb_params['num_boost_round'],
                  feval=lgbm_smape)


y_pred_val = model.predict(X_val, num_iteration=model.best_iteration)

smape(np.expm1(y_pred_val), np.expm1(Y_val))
# np.float64(13.842513376423874)



########################
# Değişken Önem Düzeyleri
########################

def plot_lgb_importances(model, plot=False, num=10):
    gain = model.feature_importance('gain')
    feat_imp = pd.DataFrame({'feature': model.feature_name(),
                             'split': model.feature_importance('split'),
                             'gain': 100 * gain / gain.sum()}).sort_values('gain', ascending=False)
    if plot:
        plt.figure(figsize=(10, 10))
        sns.set(font_scale=1)
        sns.barplot(x="gain", y="feature", data=feat_imp[0:25])
        plt.title('feature')
        plt.tight_layout()
        plt.show()
    else:
        print(feat_imp.head(num))
    return feat_imp

plot_lgb_importances(model, num=20)

plot_lgb_importances(model, num=30, plot=True)


feat_imp = plot_lgb_importances(model, num=200)

importance_zero = feat_imp[feat_imp["gain"] == 0]["feature"].values

imp_feats = [col for col in cols if col not in importance_zero]
len(imp_feats)

##################################
# Final Model
##################################

# model fit with all train data and predict test data

train = df[~df["sales"].isna()] # df.loc[~df.sales.isna()]
Y_train = train["sales"]
X_train = train[cols]


test = df.loc[df.sales.isna()]
X_test = test[cols]

X_train.shape, Y_train.shape, X_test.shape
# ((730500, 142), (730500,), (45000, 142))

lgb_params = {'num_leaves': 10,
              'learning_rate': 0.02,
              'feature_fraction': 0.8,
              'max_depth': 5,
              'verbose': 0,
              'nthread': -1,
              "num_boost_round": model.best_iteration}

training_all = lgb.Dataset(data=X_train, label=Y_train, feature_name=cols)

final_model = lgb.train(lgb_params, training_all, num_boost_round=model.best_iteration)

##############################
# Submission File
##############################
y_pred_test = final_model.predict(X_test, num_iteration=model.best_iteration)

submission_df = pd.DataFrame({"id": test["id"], "sales": test["sales"]})
submission_df["id"] = submission_df.id.astype(int)
submission_df["sales"] = np.expm1(y_pred_test)

submission_df.to_csv("submission_demand.csv", index=False)









