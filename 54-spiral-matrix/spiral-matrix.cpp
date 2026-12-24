class Solution {
    // matrix = [[1,2,3],
    //           [4,5,6],
    //           [7,8,9]]
    //
    // mat[r]    = baris ke-r (r = 0 atas, makin besar makin ke bawah)
    // mat[r][x] = kolom ke-x dari baris r (x = 0 kiri, makin besar makin ke kanan)
public:
    vector<int> spiralOrder(vector<vector<int>>& matrix) {
        vector<int> ret;

        // salinan matriks, supaya input tidak berubah
        vector<vector<int>> mat = matrix;

        while (!mat.empty()) {
            // 1) BARIS atas: mat[0], semua kolomnya dari kiri ke kanan
            // loop 1: mat = [[1,2,3],[4,5,6],[7,8,9]]
            //   x=0,1,2 -> ret = [1,2,3]
            for (int x = 0; x < mat[0].size(); x++) {
                ret.push_back(mat[0][x]);
            }
            mat.erase(mat.begin()); // baris atas sudah habis, buang
            // mat = [[4,5,6],[7,8,9]]

            // 2) KOLOM kanan: kolom terakhir (back) dari setiap baris, atas ke bawah
            // mat = [[4,5,6],[7,8,9]]
            //   r=0: mat[0].back() = 6 -> ret = [1,2,3,6], mat[0] jadi [4,5]
            //   r=1: mat[1].back() = 9 -> ret = [1,2,3,6,9], mat[1] jadi [7,8]
            if (!mat.empty() && !mat[0].empty()) {
                for (int r = 0; r < mat.size(); r++) {
                    ret.push_back(mat[r].back());
                    mat[r].pop_back(); // kolom kanan sudah habis, buang
                }
            }
            // mat = [[4,5],[7,8]]

            // 3) BARIS bawah: baris terakhir, kolomnya dari kanan ke kiri
            // mat = [[4,5],[7,8]]
            //   last = [7,8], mat jadi [[4,5]]
            //   x=1: ret tambah 8
            //   x=0: ret tambah 7 -> ret = [1,2,3,6,9,8,7]
            if (!mat.empty()) {
                vector<int> last = mat[mat.size() - 1];
                mat.pop_back(); // baris bawah sudah habis, buang
                for (int x = last.size() - 1; x >= 0; x--) {
                    ret.push_back(last[x]);
                }
            }
            // mat = [[4,5]]

            // 4) KOLOM kiri: kolom pertama (front) dari setiap baris, bawah ke atas
            // mat = [[4,5]]
            //   r=0: mat[0][0] = 4 -> ret = [1,2,3,6,9,8,7,4], mat[0] jadi [5]
            if (!mat.empty() && !mat[0].empty()) {
                for (int r = mat.size() - 1; r >= 0; r--) {
                    ret.push_back(mat[r][0]);
                    mat[r].erase(mat[r].begin()); // kolom kiri sudah habis, buang
                }
            }
            // mat = [[5]]
        }
        // loop 2: mat = [[5]]
        //   1) baris atas mat[0] = [5] -> ret = [..., 5], mat jadi []
        //   2-4) mat kosong, dilewati
        // mat kosong, while berhenti

        return ret; // [1,2,3,6,9,8,7,4,5]
    }
};