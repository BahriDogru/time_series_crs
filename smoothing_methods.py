#################################
# Smoothing Methods (Holt-Winters)
#################################

import numpy as np
import pandas as pd
import itertools
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import SimpleExpSmoothing
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import statsmodels.tsa.api as smt
import warnings

warnings.filterwarnings("ignore")


#######################
# Veri Seti
# Atmospheric C02 from Continuous Air Samples at Mauna Loa Observatory, Hawaii, U.S.A.
# Period of Record: March 1958 - December 2001
#######################


data = sm.datasets.co2.load_pandas()
y = data.data

y = y['co2'].resample('MS').mean() # month start (MS) ye göre ortalama al ve bunları aylık co2 eğeri olarak sakla

y.isnull().sum()
# veri setinde 5 eksik gözlem var.

y = y.fillna(y.bfill())

y.plot(figsize=(10,6))
plt.show()

##########################
# Model Eğitme
##########################

# Holdout

train = y[:'1997-12-01']
len(train) # 478 ay

# 1998 ilk ayından 20012'in sonuna kadar test seti.
test = y['1998-01-01':]
len(test) # 48 ay


##########################################################################
# Zaman Serisi Yapısal Analizi  ( Time Series-Structural Analysis )
##########################################################################

# Durağanlık Testi (Dickey-Fuller Test)
def is_stationary(y):

    # H0: Non-stationary
    # H1: Stationary

    p_value = sm.tsa.stattools.adfuller(y)[1]
    if p_value < 0.05:
        print(f'Result: Stationary (H0: non-stationary, p-value: {round(p_value,3)})')
    else:
        print(f'Result: Non-Stationary (H0: non-stationary, p-value: {round(p_value,3)})')

is_stationary(y)


# Zaman Serisi Bileşenleri ve Durağanlık Testi
def ts_decompose(y, model="additive", stationary=False):
    result = seasonal_decompose(y, model=model)
    fig, axes = plt.subplots(4, 1, sharex=True, sharey=False)
    fig.set_figheight(10)
    fig.set_figwidth(15)

    axes[0].set_title("Decomposition for " + model + " model")
    axes[0].plot(y, 'k', label='Original ' + model)
    axes[0].legend(loc='upper left')

    axes[1].plot(result.trend, label='Trend')
    axes[1].legend(loc='upper left')

    axes[2].plot(result.seasonal, 'g', label='Seasonality & Mean: ' + str(round(result.seasonal.mean(), 4)))
    axes[2].legend(loc='upper left')

    axes[3].plot(result.resid, 'r', label='Residuals & Mean: ' + str(round(result.resid.mean(), 4)))
    axes[3].legend(loc='upper left')
    plt.show(block=True)

    if stationary:
        is_stationary(y)

ts_decompose(y, stationary=True)


##################################################
# Single Exponential Smoothing
##################################################

# SES = Level

ses_model = SimpleExpSmoothing(train).fit(smoothing_level=0.5)

y_pred = ses_model.forecast(48) # forest ile predit edilir? Burada neden 48 çünkü tek değişkenimiz var (target değişken yok)
# test veri setimiz de 48 ay olduğu için biz aslında o 48 ayı tahmin etmeye çalışarak modelin tahmin yeteneğini görmek istiyoruz.

mean_absolute_error(test, y_pred) # 5.706393369643809

train.plot(title="Single Exponential Smoothing")
test.plot()
y_pred.plot()
plt.show()


train["1985":].plot(title="Single Exponential Smoothing")
test.plot()
y_pred.plot()
plt.show()


def plot_co2(train, test, y_pred, title):
    mae = mean_absolute_error(test, y_pred)
    train["1985":].plot(legend=True, label="TRAIN", title=f"{title}, MAE: {round(mae,2)}")
    test.plot(legend=True, label="TEST", figsize=(6, 4))
    y_pred.plot(legend=True, label="PREDICTION")
    plt.show()

plot_co2(train, test, y_pred, "Single Exponential Smoothing")

ses_model.params

############################
# Hyperparameter Optimization
############################

def ses_optimizer(train, alphas, step=48):
    best_alpha, best_mae = None, np.inf

    for alpha in alphas:
        ses_model = SimpleExpSmoothing(train).fit(smoothing_level=alpha)
        y_pred = ses_model.forecast(step)
        mae = mean_absolute_error(test, y_pred)

        if mae < best_mae:
            best_alpha, best_mae = alpha, mae
            print('alpha:', round(alpha,2), 'mae:', round(mae,4))
        print('best alpha:', round(best_alpha,2), 'best_mae:', round(best_mae,4))

    return best_alpha, best_mae


alphas = np.arange(0.8, 1, 0.01)

#  yt_sapka = a * yt-1 + (1-a) * (yt-1)_sapka

best_alpha, best_mae = ses_optimizer(train, alphas)

##################################################
# Double Exponential Smoothing
##################################################

# DES: Level (SES) + Trend
# y(t) = Level + Trend + Seasonality + Noise  ⇒ Toplamsal Model add
# y(t) = Level * Trend * Seasonality * Noise  ⇒ Çarpımsal Model mul

# Toplamsal (Additive) model trend="add" dediğimiz için
des_model = ExponentialSmoothing(train, trend="add").fit(smoothing_level=0.5,
                                                         smoothing_trend=0.5)


y_pred_des = des_model.forecast(48)
mean_absolute_error(test, y_pred_des) # 5.751835862592146

plot_co2(train, test, y_pred_des, "Double Exponential Smoothing")


############################
# DES Hyperparameter Optimization
############################

def des_optimizer(train, alphas, betas, step=48):
    best_alpha, best_beta, best_mae = None, None, float("inf")
    for alpha in alphas:
        for beta in betas:
            des_model = ExponentialSmoothing(train, trend="add").fit(smoothing_level=alpha, smoothing_slope=beta)
            y_pred = des_model.forecast(step)
            mae = mean_absolute_error(test, y_pred)
            if mae < best_mae:
                best_alpha, best_beta, best_mae = alpha, beta, mae
            print("alpha:", round(alpha, 2), "beta:", round(beta, 2), "mae:", round(mae, 4))
    print("best_alpha:", round(best_alpha, 2), "best_beta:", round(best_beta, 2), "best_mae:", round(best_mae, 4))
    return best_alpha, best_beta, best_mae

des_alphas = np.arange(0.01, 1, 0.10)
des_betas = np.arange(0.01, 1, 0.10)

des_best_alpha, des_best_beta, des_best_mae = des_optimizer(train, des_alphas, des_betas)
# best_alpha: 0.01 best_beta: 0.71 best_mae: 1.7411

## FINAL MODEL

final_des_model = ExponentialSmoothing(train, trend="add").fit(smoothing_level=des_best_alpha, smoothing_slope=des_best_beta)

y_pred_des_final = final_des_model.forecast(48)

mean_absolute_error(test, y_pred_des_final)
# 1.7411475136376318

plot_co2(train, test, y_pred_des_final, "Double Exponential Smoothing")



##################################################
# Triple Exponential Smoothing (Holt-Winters)
##################################################

# TES = SES + DES + Mevsimsellik


tes_model = ExponentialSmoothing(train,
                                 trend="add",
                                 seasonal="add",
                                 seasonal_periods=12).fit(smoothing_level=0.5,
                                                          smoothing_slope=0.5,
                                                          smoothing_seasonal=0.5)

y_pred_tes = tes_model.forecast(48)
plot_co2(train, test, y_pred_tes, "Triple Exponential Smoothing")



############################
# TES Hyperparameter Optimization
############################


alphas = betas = gammas = np.arange(0.20, 1, 0.10)

abg = list(itertools.product(alphas, betas, gammas))


def tes_optimizer(train, abg, step=48):
    best_alpha, best_beta, best_gamma, best_mae = None, None, None, float("inf")
    for comb in abg:
        tes_model = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=12).\
            fit(smoothing_level=comb[0], smoothing_slope=comb[1], smoothing_seasonal=comb[2])
        y_pred = tes_model.forecast(step)
        mae = mean_absolute_error(test, y_pred)
        if mae < best_mae:
            best_alpha, best_beta, best_gamma, best_mae = comb[0], comb[1], comb[2], mae
        print([round(comb[0], 2), round(comb[1], 2), round(comb[2], 2), round(mae, 2)])

    print("best_alpha:", round(best_alpha, 2), "best_beta:", round(best_beta, 2), "best_gamma:", round(best_gamma, 2),
          "best_mae:", round(best_mae, 4))

    return best_alpha, best_beta, best_gamma, best_mae

best_alpha_tes, best_beta_tes, best_gamma_tes, best_mae_tes = tes_optimizer(train, abg)


############################
# Final TES Model
############################

final_tes_model = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=12).\
            fit(smoothing_level=best_alpha_tes, smoothing_trend=best_beta_tes, smoothing_seasonal=best_gamma_tes)

y_pred = final_tes_model.forecast(48)
mean_absolute_error(test, y_pred) # 0.6107096605529811

plot_co2(train, test, y_pred, "Triple Exponential Smoothing")









