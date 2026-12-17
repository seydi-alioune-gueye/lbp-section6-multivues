// Section 6 : objets 3D decrits par 5 vues (LBP + plus proche voisin, SAD)
// Chaque objet est teste contre les 104 autres ("leave-one-out").
// Usage : LBP.exe [dossier_des_objets]     (par defaut : C:/GSO)

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

typedef std::vector<float> Descripteur;

const int NB_CLASSES = 5;
const int NB_VUES = 5;
const int NB_OBJETS = 21;  // par classe
const char* CLASSES[NB_CLASSES] = { "chaussure", "jouet", "bouteille", "sac", "boitier" };

// Retire le fond blanc autour de l'objet, puis le replace dans un carre 150 x 150.
cv::Mat preparer(const cv::Mat& gris)
{
    cv::Mat masque;
    cv::threshold(gris, masque, 245, 255, cv::THRESH_BINARY_INV);  // objet = non blanc
    const cv::Rect boite = cv::boundingRect(masque);
    const cv::Mat objet = boite.area() > 0 ? gris(boite) : gris;

    const int cote = std::max(objet.rows, objet.cols);
    cv::Mat carre(cote, cote, CV_8U, cv::Scalar(255)), resultat;
    objet.copyTo(carre(cv::Rect((cote - objet.cols) / 2, (cote - objet.rows) / 2, objet.cols, objet.rows)));
    cv::resize(carre, resultat, cv::Size(150, 150), 0, 0, cv::INTER_AREA);
    return resultat;
}

void ajouterLBP(const cv::Mat& gris, Descripteur& sortie)
{
    const int dl[8] = { -1, -1, -1,  0,  1,  1,  1,  0 };
    const int dc[8] = { -1,  0,  1,  1,  1,  0, -1, -1 };
    float h[256] = { 0 };

    for (int l = 1; l < gris.rows - 1; ++l)
        for (int c = 1; c < gris.cols - 1; ++c)
        {
            const uchar centre = gris.at<uchar>(l, c);
            int code = 0;
            for (int k = 0; k < 8; ++k)
                code = (code << 1) | (gris.at<uchar>(l + dl[k], c + dc[k]) > centre ? 1 : 0);
            h[code] += 1.f;
        }
    sortie.insert(sortie.end(), h, h + 256);
}

// Simple : 1 histogramme. Pyramide : 14 histogrammes (section 4).
Descripteur decrire(const cv::Mat& gris, bool pyramide)
{
    Descripteur d;
    if (!pyramide)
    {
        ajouterLBP(gris, d);
        return d;
    }
    for (int niveau = 3; niveau >= 1; --niveau)
    {
        cv::Mat reduite;
        cv::resize(gris, reduite, cv::Size(gris.cols * niveau / 3, gris.rows * niveau / 3),
                   0, 0, cv::INTER_AREA);
        for (int i = 0; i < niveau; ++i)
            for (int j = 0; j < niveau; ++j)
                ajouterLBP(reduite(cv::Range(reduite.rows * i / niveau, reduite.rows * (i + 1) / niveau),
                                   cv::Range(reduite.cols * j / niveau, reduite.cols * (j + 1) / niveau)), d);
    }
    return d;
}

enum Fusion { UNE_VUE, BOUT_A_BOUT, MAXIMUM, MOYENNE, NB_FUSIONS };
const char* NOMS[NB_FUSIONS] = { "1 vue (face)", "5 vues bout a bout", "5 vues : maximum", "5 vues : moyenne" };

Descripteur fusionner(const std::vector<Descripteur>& vues, Fusion f)
{
    if (f == UNE_VUE) return vues[2];  // image 2.jpg : vue de face

    Descripteur d;
    if (f == BOUT_A_BOUT)
    {
        for (const auto& v : vues) d.insert(d.end(), v.begin(), v.end());
        return d;
    }
    d = vues[0];
    for (size_t v = 1; v < vues.size(); ++v)
        for (size_t i = 0; i < d.size(); ++i)
            d[i] = f == MAXIMUM ? std::max(d[i], vues[v][i]) : d[i] + vues[v][i];  // "view pooling"
    if (f == MOYENNE)
        for (float& x : d) x /= vues.size();
    return d;
}

int main(int argc, char** argv)
{
    const std::string racine = argc > 1 ? argv[1] : "C:/GSO";

    std::vector<std::vector<cv::Mat>> objets;  // objets[n][vue]
    std::vector<int> labels;
    for (int c = 0; c < NB_CLASSES; ++c)
        for (int n = 1; n <= NB_OBJETS; ++n)
        {
            std::vector<cv::Mat> vues;
            for (int v = 0; v < NB_VUES; ++v)
            {
                const std::string fichier = cv::format("%s/%s/%s_%02d/%d.jpg",
                    racine.c_str(), CLASSES[c], CLASSES[c], n, v);
                const cv::Mat gris = cv::imread(fichier, cv::IMREAD_GRAYSCALE);
                if (gris.empty())
                {
                    std::cerr << "Image illisible : " << fichier << '\n';
                    return 1;
                }
                vues.push_back(preparer(gris));
            }
            objets.push_back(vues);
            labels.push_back(c);
        }
    std::cout << objets.size() << " objets, " << NB_VUES << " vues chacun (hasard : 20 %)\n\n";

    std::ofstream csv("resultats_section6.csv");
    csv << "Echelle;Vues;Taille;Reconnaissance";
    for (int c = 0; c < NB_CLASSES; ++c) csv << ';' << CLASSES[c];
    csv << '\n';
    std::printf("Echelle Vues                Taille     Taux    chaussure jouet bouteille sac boitier  (bons sur %d)\n",
                NB_OBJETS);

    for (int pyramide = 0; pyramide < 2; ++pyramide)
    {
        std::vector<std::vector<Descripteur>> parVue;
        for (const auto& vues : objets)
        {
            std::vector<Descripteur> d;
            for (const auto& image : vues) d.push_back(decrire(image, pyramide == 1));
            parVue.push_back(d);
        }

        for (int f = 0; f < NB_FUSIONS; ++f)
        {
            std::vector<Descripteur> base;
            for (const auto& d : parVue) base.push_back(fusionner(d, static_cast<Fusion>(f)));

            int bons[NB_CLASSES] = { 0 };
            int total = 0;
            for (size_t t = 0; t < base.size(); ++t)
            {
                float meilleur = 0;
                int predit = -1;
                for (size_t e = 0; e < base.size(); ++e)
                {
                    if (e == t) continue;  // l'objet teste n'est pas dans le training
                    float sad = 0;
                    for (size_t i = 0; i < base[t].size(); ++i) sad += std::abs(base[t][i] - base[e][i]);
                    if (predit < 0 || sad < meilleur) { meilleur = sad; predit = labels[e]; }
                }
                if (predit == labels[t]) { ++bons[predit]; ++total; }
            }

            const double taux = 100.0 * total / base.size();
            const char* echelle = pyramide ? "multi" : "simple";
            const int taille = static_cast<int>(base[0].size());
            std::printf("%-7s %-19s %6d  %6.2f %%  %9d %5d %9d %3d %7d\n", echelle, NOMS[f], taille, taux,
                        bons[0], bons[1], bons[2], bons[3], bons[4]);
            csv << echelle << ';' << NOMS[f] << ';' << taille << ';' << taux;
            for (int c = 0; c < NB_CLASSES; ++c) csv << ';' << bons[c];
            csv << '\n';
        }
    }
    return 0;
}
