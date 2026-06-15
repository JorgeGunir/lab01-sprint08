############################################################
# Proyecto: Segmentación de clientes - Mall Customers Dataset
# Archivo preparado para entregar en GitHub como .R
############################################################

# ==========================================================
# 0. Paquetes necesarios
# ==========================================================
# Si no tienes algún paquete instalado, descomenta estas líneas:
# install.packages("ggplot2")
# install.packages("cluster")

library(ggplot2)
library(cluster)

set.seed(123)

# ==========================================================
# 1. Carga del dataset
# ==========================================================
# El archivo Mall_Customers.csv debe estar en el mismo directorio de trabajo.
archivo <- "Mall_Customers.csv"

if (!file.exists(archivo)) {
  stop("No se encuentra Mall_Customers.csv. Coloca el archivo en el directorio de trabajo o ajusta la ruta.")
}

mall <- read.csv(archivo, stringsAsFactors = FALSE)

cat("\n==============================\n")
cat("1. Carga y primeras filas\n")
cat("==============================\n")
print(head(mall))

# ==========================================================
# 2. Exploración y limpieza de datos
# ==========================================================
cat("\n==============================\n")
cat("2. Exploración inicial\n")
cat("==============================\n")
cat("Dimensiones del dataset:\n")
print(dim(mall))

cat("\nEstructura del dataset:\n")
str(mall)

cat("\nResumen estadístico:\n")
print(summary(mall))

cat("\nValores nulos por columna:\n")
print(colSums(is.na(mall)))

cat("\nRegistros duplicados:\n")
print(sum(duplicated(mall)))

# Renombrar columnas para facilitar el manejo en R.
colnames(mall) <- c("CustomerID", "Genre", "Age", "Annual_Income_k", "Spending_Score")

# Codificación de Genre: 1 = Male, 0 = Female.
mall$Genre_num <- ifelse(mall$Genre == "Male", 1, 0)

# Normalización de variables numéricas clave con scale().
mall$Annual_Income_scaled <- as.numeric(scale(mall$Annual_Income_k))
mall$Spending_Score_scaled <- as.numeric(scale(mall$Spending_Score))

# Dataset que se utilizará para los modelos de clustering.
# Se emplean las dos variables principales del ejercicio: ingreso anual y puntuación de gasto.
datos_modelo <- mall[, c("Annual_Income_scaled", "Spending_Score_scaled")]

cat("\nDataset preparado para clustering:\n")
print(head(datos_modelo))

# ==========================================================
# 3. Exploración de variables
# ==========================================================
cat("\n==============================\n")
cat("3. Exploración de variables\n")
cat("==============================\n")

print(table(mall$Genre))

# Histogramas básicos.
plot_hist_age <- ggplot(mall, aes(x = Age)) +
  geom_histogram(bins = 20, color = "white") +
  labs(title = "Distribución de edad", x = "Edad", y = "Frecuencia") +
  theme_minimal()

plot_hist_income <- ggplot(mall, aes(x = Annual_Income_k)) +
  geom_histogram(bins = 20, color = "white") +
  labs(title = "Distribución de ingresos anuales", x = "Ingresos anuales (k$)", y = "Frecuencia") +
  theme_minimal()

plot_hist_spending <- ggplot(mall, aes(x = Spending_Score)) +
  geom_histogram(bins = 20, color = "white") +
  labs(title = "Distribución de puntuación de gasto", x = "Spending Score (1-100)", y = "Frecuencia") +
  theme_minimal()

print(plot_hist_age)
print(plot_hist_income)
print(plot_hist_spending)

# Diagramas de caja para observar posibles valores extremos.
plot_box_income <- ggplot(mall, aes(y = Annual_Income_k)) +
  geom_boxplot() +
  labs(title = "Boxplot de ingresos anuales", y = "Ingresos anuales (k$)") +
  theme_minimal()

plot_box_spending <- ggplot(mall, aes(y = Spending_Score)) +
  geom_boxplot() +
  labs(title = "Boxplot de Spending Score", y = "Spending Score (1-100)") +
  theme_minimal()

print(plot_box_income)
print(plot_box_spending)

# ==========================================================
# 4. Modelo 1: K-Means
# ==========================================================
cat("\n==============================\n")
cat("4. Modelo K-Means\n")
cat("==============================\n")

# Método del codo: se prueban diferentes números de clusters.
k_values <- 2:6
wss <- sapply(k_values, function(k) {
  kmeans(datos_modelo, centers = k, nstart = 25)$tot.withinss
})

resultado_codo <- data.frame(k = k_values, WSS = wss)
cat("\nSuma de cuadrados interna para cada k:\n")
print(resultado_codo)

plot(resultado_codo$k, resultado_codo$WSS,
     type = "b", pch = 19, frame = FALSE,
     xlab = "Número de clusters (k)",
     ylab = "Suma de cuadrados interna total (WSS)",
     main = "Método del codo para K-Means")

# En el Mall Customers Dataset, el codo suele observarse en k = 5.
k_optimo <- 5

# Entrenar K-Means con el número óptimo elegido.
kmeans_model <- kmeans(datos_modelo, centers = k_optimo, nstart = 25)
mall$Cluster_KMeans <- as.factor(kmeans_model$cluster)

cat("\nTamaño de los clusters de K-Means:\n")
print(table(mall$Cluster_KMeans))

# ==========================================================
# 5. Modelo 2: Clustering jerárquico
# ==========================================================
cat("\n==============================\n")
cat("5. Modelo de clustering jerárquico\n")
cat("==============================\n")

# Matriz de distancias euclídeas.
distancias <- dist(datos_modelo, method = "euclidean")

# Clustering jerárquico con método ward.D, tal como pide el enunciado.
hclust_model <- hclust(distancias, method = "ward.D")

# Dendrograma.
plot(hclust_model,
     labels = FALSE,
     hang = -1,
     main = "Dendrograma - Clustering jerárquico con ward.D",
     xlab = "Clientes",
     ylab = "Distancia")
rect.hclust(hclust_model, k = k_optimo, border = 2:6)

# Cortar el dendrograma en el mismo número de clusters que K-Means.
mall$Cluster_Hierarchical <- as.factor(cutree(hclust_model, k = k_optimo))

cat("\nTamaño de los clusters jerárquicos:\n")
print(table(mall$Cluster_Hierarchical))

# ==========================================================
# 6. Evaluación de modelos con silueta
# ==========================================================
cat("\n==============================\n")
cat("6. Evaluación con silueta\n")
cat("==============================\n")

silhouette_kmeans <- silhouette(as.numeric(mall$Cluster_KMeans), distancias)
avg_silhouette_kmeans <- mean(silhouette_kmeans[, 3])

silhouette_hierarchical <- silhouette(as.numeric(mall$Cluster_Hierarchical), distancias)
avg_silhouette_hierarchical <- mean(silhouette_hierarchical[, 3])

cat("Promedio de silueta K-Means:", round(avg_silhouette_kmeans, 4), "\n")
cat("Promedio de silueta Jerárquico:", round(avg_silhouette_hierarchical, 4), "\n")

if (avg_silhouette_kmeans > avg_silhouette_hierarchical) {
  mejor_modelo <- "K-Means"
} else {
  mejor_modelo <- "Clustering jerárquico"
}

cat("Modelo seleccionado por mayor promedio de silueta:", mejor_modelo, "\n")

# Gráficos de silueta.
plot(silhouette_kmeans, main = "Silueta - K-Means")
plot(silhouette_hierarchical, main = "Silueta - Clustering jerárquico")

# ==========================================================
# 7. Visualización de clusters
# ==========================================================
cat("\n==============================\n")
cat("7. Visualización de clusters\n")
cat("==============================\n")

plot_kmeans <- ggplot(mall, aes(x = Annual_Income_k,
                                y = Spending_Score,
                                color = Cluster_KMeans)) +
  geom_point(size = 3, alpha = 0.85) +
  labs(title = "Segmentación de clientes con K-Means",
       x = "Ingresos anuales (k$)",
       y = "Spending Score (1-100)",
       color = "Cluster") +
  theme_minimal()

plot_hierarchical <- ggplot(mall, aes(x = Annual_Income_k,
                                      y = Spending_Score,
                                      color = Cluster_Hierarchical)) +
  geom_point(size = 3, alpha = 0.85) +
  labs(title = "Segmentación de clientes con clustering jerárquico",
       x = "Ingresos anuales (k$)",
       y = "Spending Score (1-100)",
       color = "Cluster") +
  theme_minimal()

print(plot_kmeans)
print(plot_hierarchical)

# ==========================================================
# 8. Análisis descriptivo e interpretación de segmentos
# ==========================================================
cat("\n==============================\n")
cat("8. Análisis descriptivo de segmentos\n")
cat("==============================\n")

# Función para crear una tabla resumen con medias por cluster.
crear_resumen <- function(data, cluster_col) {
  medias <- aggregate(data[, c("Age", "Annual_Income_k", "Spending_Score", "Genre_num")],
                      by = list(Cluster = data[[cluster_col]]),
                      FUN = mean)
  n_clientes <- aggregate(data$CustomerID,
                          by = list(Cluster = data[[cluster_col]]),
                          FUN = length)
  colnames(n_clientes)[2] <- "N_clientes"
  resumen <- merge(n_clientes, medias, by = "Cluster")
  resumen$Porcentaje_hombres <- round(resumen$Genre_num * 100, 1)
  resumen$Genre_num <- NULL
  resumen[, c("Age", "Annual_Income_k", "Spending_Score")] <-
    round(resumen[, c("Age", "Annual_Income_k", "Spending_Score")], 2)
  return(resumen)
}

resumen_kmeans <- crear_resumen(mall, "Cluster_KMeans")
resumen_hierarchical <- crear_resumen(mall, "Cluster_Hierarchical")

cat("\nResumen descriptivo por cluster - K-Means:\n")
print(resumen_kmeans)

cat("\nResumen descriptivo por cluster - Clustering jerárquico:\n")
print(resumen_hierarchical)

# Interpretación básica automática según ingresos y gasto.
mediana_ingresos <- median(mall$Annual_Income_k)
mediana_gasto <- median(mall$Spending_Score)

crear_perfil <- function(ingreso, gasto) {
  if (ingreso >= mediana_ingresos & gasto >= mediana_gasto) {
    return("Ingresos altos/medios-altos y gasto alto: clientes valiosos o premium.")
  } else if (ingreso >= mediana_ingresos & gasto < mediana_gasto) {
    return("Ingresos altos/medios-altos y gasto bajo: clientes con potencial de activación.")
  } else if (ingreso < mediana_ingresos & gasto >= mediana_gasto) {
    return("Ingresos bajos/medios-bajos y gasto alto: clientes impulsivos o muy receptivos a promociones.")
  } else {
    return("Ingresos bajos/medios-bajos y gasto bajo: clientes de bajo valor actual.")
  }
}

resumen_kmeans$Perfil <- mapply(crear_perfil,
                                resumen_kmeans$Annual_Income_k,
                                resumen_kmeans$Spending_Score)

resumen_hierarchical$Perfil <- mapply(crear_perfil,
                                      resumen_hierarchical$Annual_Income_k,
                                      resumen_hierarchical$Spending_Score)

cat("\nInterpretación de perfiles - K-Means:\n")
for (i in seq_len(nrow(resumen_kmeans))) {
  cat("Cluster", resumen_kmeans$Cluster[i], ":", resumen_kmeans$Perfil[i], "\n")
}

cat("\nInterpretación de perfiles - Clustering jerárquico:\n")
for (i in seq_len(nrow(resumen_hierarchical))) {
  cat("Cluster", resumen_hierarchical$Cluster[i], ":", resumen_hierarchical$Perfil[i], "\n")
}

# ==========================================================
# 9. Conclusión final
# ==========================================================
cat("\n==============================\n")
cat("9. Conclusión final\n")
cat("==============================\n")
cat("Se han preparado los datos, codificado Genre, normalizado las variables clave,\n")
cat("entrenado K-Means y clustering jerárquico, evaluado ambos modelos con silueta\n")
cat("y generado visualizaciones y perfiles descriptivos por segmento.\n")
cat("Según la silueta media, el mejor modelo para estos datos es:", mejor_modelo, "\n")
