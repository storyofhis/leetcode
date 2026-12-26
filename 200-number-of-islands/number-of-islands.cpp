class Solution {
private:
    bool isValid(int row, int col, vector<vector<char>>& grid, vector<vector<bool>>& visited) {
        int m = grid.size();
        int n = grid[0].size();

        return row >= 0 && row < m && col >= 0 && col < n
            && grid[row][col] == '1'
            && !visited[row][col];
    }

public:
    int numIslands(vector<vector<char>>& grid) {
        int m = grid.size();
        int n = grid[0].size();
        int ans = 0;

        vector<vector<bool>> visited(m, vector<bool>(n, false));

        int dr[4] = {1, -1, 0, 0};
        int dc[4] = {0, 0, 1, -1};

        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                // bukan daratan, atau sudah dikunjungi -> lewati
                if (grid[i][j] != '1' || visited[i][j]) continue;

                // daratan baru yang belum dikunjungi = pulau baru
                ans++;

                queue<pair<int, int>> q;
                q.push({i, j});
                visited[i][j] = true;

                while (!q.empty()) {
                    int row = q.front().first;
                    int col = q.front().second;
                    q.pop();

                    for (int x = 0; x < 4; x++) {
                        int nrow = row + dr[x];
                        int ncol = col + dc[x];

                        if (isValid(nrow, ncol, grid, visited)) {
                            visited[nrow][ncol] = true;
                            q.push({nrow, ncol});
                        }
                    }
                }
            }
        }
        return ans;
    }
};