class Solution {
private: 
    bool isValid(int row, int col, vector<vector<int>>& grid) {
        int m = grid.size();
        int n = grid[0].size();
        // di dalam grid DAN jeruk segar (1)
        return row >= 0 && row < m && col >= 0 && col < n && grid[row][col] == 1;
    }
public:
    int orangesRotting(vector<vector<int>>& grid) {
        int m = grid.size();
        int n = grid[0].size();

        queue<pair<int, int>> q;
        int fresh = 0;

        // masukkan SEMUA jeruk busuk ke queue, dan hitung jeruk segar
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                if (grid[i][j] == 2) {
                    q.push({i, j});
                } else if (grid[i][j] == 1) {
                    fresh++;
                }
            }
        }

        // tidak ada jeruk segar sama sekali
        if (fresh == 0) return 0;

        // 4 arah: bawah, atas, kanan, kiri
        int dr[4] = {1, -1, 0, 0};
        int dc[4] = {0, 0, 1, -1};
        int minutes = 0;

        // setiap putaran while = satu menit
        while (!q.empty() && fresh > 0) {
            int size = q.size(); // jumlah jeruk busuk di menit ini

            for (int k = 0; k < size; k++) {
                int row = q.front().first;
                int col = q.front().second;
                q.pop();

                for (int x = 0; x < 4; x++) {
                    int nrow = row + dr[x];
                    int ncol = col + dc[x];

                    if (isValid(nrow, ncol, grid)) {
                        grid[nrow][ncol] = 2; // jadi busuk
                        fresh--;
                        q.push({nrow, ncol});
                    }
                }
            }

            minutes++;
        }

        
        return fresh == 0 ? minutes : -1;
    }
};