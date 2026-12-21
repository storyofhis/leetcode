class Solution {
    // Atas: [top][left] -> [top][right], lalu top++
    // Kanan: [top][right] -> [bottom][right], lalu right--
    // Bawah: [bottom][right] -> [bottom][left], lalu bottom--
    // Kiri: [bottom][left] -> [top][left], lalu left++

    // matrix = [[1,2,3],[4,5,6],[7,8,9]]
public:
    vector<int> spiralOrder(vector<vector<int>>& matrix) {
        int m = matrix.size();
        int n = matrix[0].size();

        vector<int> ans;

        // batas area yang belum diambil
        int top = 0, bottom = m-1; // -> sumbu y
        int left = 0, right = n-1; // -> sumbu x

        while(top <= bottom && left <= right) { 
            // 1. atas: kiri -> kanan
            for (int j = left; j <= right; j++) {
                ans.push_back(matrix[top][j]);
            }
            top++;

            // 2. kanan: atas -> bawah
            for (int i = top; i <= bottom; i++) {
                ans.push_back(matrix[i][right]);
            }
            right--;

            // 3. bawah: kanan -> kiri (hanya jika masih ada baris)
            if (top <= bottom) {
                for (int j = right; j >= left; j--)
                    ans.push_back(matrix[bottom][j]);
                bottom--;
            }

            // 4. kiri: bawah -> atas (hanya jika masih ada kolom)
            if (left <= right) {
                for (int i = bottom; i >= top; i--)
                    ans.push_back(matrix[i][left]);
                left++;
            }
        }
        return ans;
    }
};